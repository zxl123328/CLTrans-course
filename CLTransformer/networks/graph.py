import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.activations import ACT2FN
import os
from CLTransformer.Parameters import Parameters
from torch_geometric.nn import GCNConv, GATConv
from CLTransformer.networks.dtf1 import AddNorm, PositionWiseFFN
from CLTransformer.networks.optim import _get_activation_fn


class SelfAttention(nn.Module):
    def __init__(self, args: Parameters):
        super().__init__()
        self.self = BartAttention(args.hidden_size, args.nhead, args.dropout_rate)
        self.layer_norm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.dropout = nn.Dropout(args.dropout_rate)

    def forward(self, hidden_states, attention_mask=None, output_attentions=False, extra_attn=None):
        residual = hidden_states
        hidden_states, attn_weights, _ = self.self(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            extra_attn=extra_attn,
        )
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        hidden_states = self.layer_norm(hidden_states)
        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        return outputs


class BartAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            dropout: float = 0.0,
            is_decoder: bool = False,
            bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        assert (
                self.head_dim * num_heads == self.embed_dim
        ), f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {num_heads})."
        self.scaling = self.head_dim ** -0.5
        self.is_decoder = is_decoder

        # Linear projections
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
            self,
            hidden_states: torch.Tensor,
            key_value_states=None,
            past_key_value=None,
            attention_mask=None,
            output_attentions: bool = False,
            extra_attn=None,
            only_attn=False,
    ):
        """
        Input shape: Batch x Time x Channel

        Args:
            hidden_states: Query tensor (batch_size, tgt_len, embed_dim)
            key_value_states: Key/Value tensor for cross-attention
            past_key_value: Precomputed key/value for fast decoding
            attention_mask: Attention mask (batch_size, 1, tgt_len, src_len)
            output_attentions: Whether to return attention weights
            extra_attn: Extra attention bias (e.g., spatial/edge encoding)
            only_attn: Only return attention weights without computing output
        """
        # Determine if this is cross-attention
        is_cross_attention = key_value_states is not None
        bsz, tgt_len, embed_dim = hidden_states.size()

        # Query projection
        query_states = self.q_proj(hidden_states) * self.scaling

        # Key/Value projection
        if is_cross_attention and past_key_value is not None:
            # Reuse past key/value for cross-attention
            key_states = past_key_value[0]
            value_states = past_key_value[1]
        elif is_cross_attention:
            # Cross-attention (new key/value)
            key_states = self._shape(self.k_proj(key_value_states), -1, bsz)
            value_states = self._shape(self.v_proj(key_value_states), -1, bsz)
        elif past_key_value is not None:
            # Self-attention with past key/value (decoder)
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        else:
            # Standard self-attention
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz)

        # Save past key/value for decoder
        if self.is_decoder:
            past_key_value = (key_states, value_states)

        # Reshape for attention computation
        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape)
        value_states = value_states.view(*proj_shape)

        # Compute attention scores
        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))

        # Add extra attention bias (e.g., graph embeddings)
        if extra_attn is not None:
            attn_weights += extra_attn

        # Validate attention weights shape
        assert attn_weights.size() == (
            bsz * self.num_heads,
            tgt_len,
            src_len,
        ), f"Attention weights shape mismatch: expected {(bsz * self.num_heads, tgt_len, src_len)}, got {attn_weights.size()}"

        # Apply attention mask
        if attention_mask is not None:
            assert attention_mask.size() == (
                bsz,
                1,
                tgt_len,
                src_len,
            ), f"Attention mask shape mismatch: expected {(bsz, 1, tgt_len, src_len)}, got {attention_mask.size()}"
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len) + attention_mask
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        # Softmax normalization
        attn_weights = F.softmax(attn_weights, dim=-1)

        # Prepare attention weights for output
        if output_attentions:
            attn_weights_reshaped = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights_reshaped.view(bsz * self.num_heads, tgt_len, src_len)
        else:
            attn_weights_reshaped = None

        # Only return attention weights if requested
        if only_attn:
            return attn_weights_reshaped

        # Apply dropout to attention weights
        attn_probs = F.dropout(attn_weights, p=self.dropout, training=self.training)

        # Compute attention output
        attn_output = torch.bmm(attn_probs, value_states)

        # Validate output shape
        assert attn_output.size() == (
            bsz * self.num_heads,
            tgt_len,
            self.head_dim,
        ), f"Attention output shape mismatch: expected {(bsz * self.num_heads, tgt_len, self.head_dim)}, got {attn_output.size()}"

        # Reshape back to original dimensions
        attn_output = (
            attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
                .transpose(1, 2)
                .reshape(bsz, tgt_len, embed_dim)
        )

        # Final projection
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights_reshaped, past_key_value


class GraphLayer(nn.Module):
    def __init__(self, args: Parameters, last=False):
        super(GraphLayer, self).__init__()
        self.args = args
        self.last = last

        # Activation function
        class _Actfn(nn.Module):
            def __init__(self):
                super(_Actfn, self).__init__()
                if isinstance(args.activation, str):
                    self.intermediate_act_fn = ACT2FN[args.activation]
                else:
                    self.intermediate_act_fn = _get_activation_fn(args.activation)

            def forward(self, x):
                return self.intermediate_act_fn(x)

        # Select graph attention mechanism
        if self.args.graph == 'GRAPHORMER':
            self.hir_attn = SelfAttention(args)
        elif self.args.graph == 'GCN':
            self.hir_attn = GCNConv(args.hidden_size, args.hidden_size)
        elif self.args.graph == 'GAT':
            self.hir_attn = GATConv(args.hidden_size, args.hidden_size, 1)
        else:
            raise ValueError(f"Unsupported graph type: {self.args.graph}")

        # Cross attention for last layer
        if last:
            self.cross_attn = BartAttention(args.hidden_size, 8, args.dropout_rate, True)
            self.cross_layer_norm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
            self.classifier = nn.Linear(args.hidden_size, args.hidden_size)

        # Feed-forward network
        self.output_layer = nn.Sequential(
            nn.Linear(args.hidden_size, args.dim_feedforward),
            _Actfn(),
            nn.Linear(args.dim_feedforward, args.hidden_size),
        )
        self.add_norm = AddNorm(hidden_size=args.hidden_size, layer_norm_eps=args.layer_norm_eps)
        self.dropout = nn.Dropout(args.dropout_rate)

    def forward(self, label_emb, extra_attn, inputs_embeds, self_attn_mask=None, cross_attn_mask=None):
        # Graph attention forward pass
        if self.args.graph == 'GRAPHORMER':
            label_emb = self.hir_attn(label_emb, attention_mask=self_attn_mask, extra_attn=extra_attn)[0]
        elif self.args.graph in ['GCN', 'GAT']:
            label_emb = self.hir_attn(label_emb.squeeze(0), edge_index=extra_attn)

        # Cross attention for last layer
        if self.last:
            label_emb = label_emb.expand(inputs_embeds.size(0), -1, -1)
            label_emb, attn_weights, _ = self.cross_attn(
                inputs_embeds,
                label_emb,
                attention_mask=cross_attn_mask.unsqueeze(1),
                output_attentions=True,
                only_attn=False
            )

        # Add & norm with feed-forward
        label_emb = self.add_norm(label_emb, self.output_layer(label_emb))

        # Final classification for last layer
        if self.last:
            label_emb = self.dropout(self.classifier(label_emb))

        return label_emb


class GraphEncoder(nn.Module):
    def __init__(self, args: Parameters, graph=False, layer=1, data_path=None, threshold=0.01, tau=1):
        super(GraphEncoder, self).__init__()
        self.args = args
        self.tau = tau
        self.graph = graph
        self.threshold = threshold

        # Load label dictionary
        self.label_dict = [line.strip() for line in open(f"{data_path}/AckType.txt").readlines()]
        self.label_dict = {i: v for i, v in enumerate(self.label_dict)}
        self.label_num = len(self.label_dict)

        # Graph layers
        self.hir_layers = nn.ModuleList([GraphLayer(args, last=i == layer - 1) for i in range(layer)])

        # Target attention and classification
        self.target_attn = BartAttention(args.hidden_size, args.nhead, args.dropout_rate, True)
        self.add_norm = AddNorm(hidden_size=args.hidden_size, layer_norm_eps=args.layer_norm_eps)
        self.output_layer = PositionWiseFFN(
            dim_in=args.hidden_size,
            dim_feedforward=args.dim_feedforward,
            dim_out=args.hidden_size
        )
        self.classifier = nn.Linear(args.hidden_size, args.fea_size)

        # Graph initialization
        if graph:
            # Load label hierarchy
            label_hier = torch.load(os.path.join(data_path, 'slot.pt'))
            path_dict = {}
            num_class = 0
            for s in label_hier:
                for v in label_hier[s]:
                    path_dict[v] = s
                    if num_class < v:
                        num_class = v

            # Graph structure initialization
            if self.args.graph:
                num_class += 1
                # Complete path dictionary
                for i in range(num_class):
                    if i not in path_dict:
                        path_dict[i] = i

                # Compute node roots
                self.inverse_label_list = {}

                def get_root(path_dict, n):
                    ret = []
                    while path_dict[n] != n:
                        ret.append(n)
                        n = path_dict[n]
                    ret.append(n)
                    return ret

                for i in range(num_class):
                    self.inverse_label_list[i] = get_root(path_dict, i) + [-1]

                # Distance matrix computation
                label_range = torch.arange(len(self.inverse_label_list))
                self.label_id = label_range
                node_list = {}

                def get_distance(node1, node2):
                    p = 0
                    q = 0
                    node_list[(node1, node2)] = a = []
                    node1_path = self.inverse_label_list[node1]
                    node2_path = self.inverse_label_list[node2]
                    while p < len(node1_path) and q < len(node2_path):
                        if node1_path[p] > node2_path[q]:
                            a.append(node1_path[p])
                            p += 1
                        elif node1_path[p] < node2_path[q]:
                            a.append(node2_path[q])
                            q += 1
                        else:
                            break
                    return p + q

                # Initialize distance and edge matrices
                self.distance_mat = self.label_id.reshape(1, -1).repeat(self.label_id.size(0), 1)
                hier_mat_t = self.label_id.reshape(-1, 1).repeat(1, self.label_id.size(0))
                self.distance_mat = torch.tensor([
                    get_distance(i, j) for i in self.label_id for j in self.label_id
                ]).view(self.label_id.size(0), self.label_id.size(0))

                # Edge matrix
                self.edge_mat = torch.zeros(len(self.inverse_label_list), len(self.inverse_label_list), 15,
                                            dtype=torch.long)
                for i in range(len(self.inverse_label_list)):
                    for j in range(len(self.inverse_label_list)):
                        edge_list = node_list.get((i, j), [])
                        if len(edge_list) > 15:
                            edge_list = edge_list[:15]  # Truncate to max length
                        self.edge_mat[i, j, :len(edge_list)] = torch.tensor(edge_list) + 1
                self.edge_mat = self.edge_mat.view(-1, self.edge_mat.size(-1))

                # Embeddings for graph structure
                self.id_embedding = nn.Embedding(len(self.inverse_label_list) + 1, args.hidden_size,
                                                 padding_idx=len(self.inverse_label_list))
                self.distance_embedding = nn.Embedding(10, 1, padding_idx=0)
                self.edge_embedding = nn.Embedding(len(self.inverse_label_list) + 1, 1, padding_idx=0)

                # Register as non-trainable parameters
                self.label_id = nn.Parameter(self.label_id, requires_grad=False)
                self.edge_mat = nn.Parameter(self.edge_mat, requires_grad=False)
                self.distance_mat = nn.Parameter(self.distance_mat, requires_grad=False)

            # Edge list for GCN/GAT
            self.edge_list = [[v, i] for v, i in path_dict.items()]
            self.edge_list += [[i, v] for v, i in path_dict.items()]
            self.edge_list = nn.Parameter(torch.tensor(self.edge_list).transpose(0, 1), requires_grad=False)

    def forward(self, inputs_embeds, attention_mask, labels):
        """
        Forward pass for GraphEncoder

        Args:
            inputs_embeds: Input embeddings (batch_size, seq_len, hidden_size)
            attention_mask: Input attention mask (batch_size, seq_len)
            labels: Target labels (batch_size,)

        Returns:
            contrast_mask: Classification output (batch_size, seq_len, fea_size)
        """
        # Initialize label embeddings
        label_emb = self.id_embedding(self.label_id[:, None]).view(1, -1, self.args.hidden_size)
        label_attn_mask = torch.ones(1, self.label_num, device=label_emb.device)
        target_emb = self.id_embedding(labels)
        extra_attn = None

        # Create attention masks
        self_attn_mask = (label_attn_mask * 1.).t().mm(label_attn_mask * 1.).unsqueeze(0).unsqueeze(0)
        cross_attn_mask = (attention_mask * 1.).unsqueeze(-1).bmm(
            (label_attn_mask.unsqueeze(0) * 1.).repeat(attention_mask.size(0), 1, 1)
        )
        expand_size = 1

        # Prepare extra attention for graph models
        if self.graph:
            if self.args.graph == 'GRAPHORMER':
                # Compute extra attention from distance and edge embeddings
                extra_attn = self.distance_embedding(self.distance_mat) + self.edge_embedding(self.edge_mat).sum(
                    dim=1) / (self.distance_mat.view(-1, 1) + 1e-8)
                extra_attn = extra_attn.view(self.label_num, 1, self.label_num, 1).expand(-1, expand_size, -1,
                                                                                          expand_size)
                extra_attn = extra_attn.reshape(self.label_num * expand_size, -1)
            elif self.args.graph in ['GCN', 'GAT']:
                extra_attn = self.edge_list

        # Forward pass through graph layers
        for hir_layer in self.hir_layers:
            label_emb = hir_layer(label_emb, extra_attn, inputs_embeds, self_attn_mask, cross_attn_mask)

        # Target attention
        input_label_emb = label_emb
        contrast_mask, attn_weights, _ = self.target_attn(
            input_label_emb,
            target_emb,
            attention_mask=attention_mask.unsqueeze(1).unsqueeze(-1),
            output_attentions=True,
            only_attn=False
        )

        # Final feed-forward and classification
        contrast_mask = self.add_norm(contrast_mask, self.output_layer(contrast_mask))
        contrast_mask = self.classifier(contrast_mask)

        return contrast_mask