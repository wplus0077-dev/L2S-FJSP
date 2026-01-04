import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Identity
from torch_geometric.nn import GATConv

# ===========================
# Graph Neural Network Layers
# ===========================
class HGATLayer(nn.Module):
    '''
    Heterogeneous Graph Attention Layer for Machine node embedding

    Reference:
    Wen Song, Xinyang Chen, Qiqiang Li, and Zhiguang Cao. Flexible job-shop scheduling
    via graph neural network and deep reinforcement learning. IEEE Transactions on Industrial Informatics, 2022.
    '''
    def __init__(self,
                 in_feats,
                 out_feats,
                 num_head,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False,
                 activation=None):
        super(HGATLayer, self).__init__()
        self._num_heads = num_head  # single head is used in the actual experiment
        self._in_src_feats = in_feats[0]
        self._in_dst_feats = in_feats[1]
        self._out_feats = out_feats

        if isinstance(in_feats, tuple):
            self.fc_src = nn.Linear(self._in_src_feats, out_feats * num_head, bias=False)  # 操作节点
            self.fc_dst = nn.Linear(self._in_dst_feats, out_feats * num_head, bias=False)  # 机器节点
        else:
            self.fc = nn.Linear(self._in_src_feats, out_feats * num_head, bias=False)

        self.attn_l = nn.Parameter(torch.rand(size=(1, num_head, out_feats), dtype=torch.float))
        self.attn_r = nn.Parameter(torch.rand(size=(1, num_head, out_feats), dtype=torch.float))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        # Deprecated in final experiment
        if residual:
            if self._in_dst_feats != out_feats:
                self.res_fc = nn.Linear(
                    self._in_dst_feats, num_head * out_feats, bias=False)
            else:
                self.res_fc = Identity()
        else:
            self.register_buffer('res_fc', None)
        self.reset_parameters()
        self.activation = activation

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        if hasattr(self, 'fc'):
            nn.init.xavier_normal_(self.fc.weight, gain=gain)
        else:
            nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)

    def forward(self, ope_ma_adj_batch, feat):
        h_src = self.feat_drop(feat[0])
        h_dst = self.feat_drop(feat[1])
        if not hasattr(self, 'fc_src'):
            self.fc_src, self.fc_dst = self.fc, self.fc
        feat_src = self.fc_src(h_src)
        feat_dst = self.fc_dst(h_dst)

        el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1)
        er = (feat_dst * self.attn_r).sum(dim=-1).unsqueeze(-1)
        el_add = ope_ma_adj_batch.unsqueeze(-1) * el.unsqueeze(-2)
        a = el_add + ope_ma_adj_batch.unsqueeze(-1) * er.unsqueeze(-3)
        eijk = self.leaky_relu(a)
        ekk = self.leaky_relu(er + er)

        mask = torch.cat((ope_ma_adj_batch.unsqueeze(-1)==1,
                          torch.full(size=(ope_ma_adj_batch.size(0), 1,
                                           ope_ma_adj_batch.size(2), 1),
                                     dtype=torch.bool, fill_value=True, device=ope_ma_adj_batch.device)), dim=-3)
        e = torch.cat((eijk, ekk.unsqueeze(-3)), dim=-3)
        e[~mask] = float('-inf')
        alpha = F.softmax(e.squeeze(-1), dim=-2)
        alpha_ijk = alpha[..., :-1, :]
        alpha_kk = alpha[..., -1, :].unsqueeze(-2)

        Wmu_ijk = feat_src.unsqueeze(-2)
        a = Wmu_ijk * alpha_ijk.unsqueeze(-1)
        b = torch.sum(a, dim=-3)
        c = feat_dst * alpha_kk.squeeze().unsqueeze(-1)
        nu_k_prime = torch.sigmoid(b+c)
        return nu_k_prime


class GATLayer(nn.Module):
    """
    Dual Graph Attention Network Layer
    Processes both precedence constraints and machine constraints

    Reference:
    Cong Zhang, Zhiguang Cao, Wen Song, Yaoxin Wu, and Jie Zhang.
    Deep reinforcement learning guided improvement heuristic for job shop scheduling.
    In The Twelfth International Conference on Learning Representations, 2024.
    """
    def __init__(self, in_channels, out_channels, dropout, concat, num_heads=2):
        super(GATLayer, self).__init__()
        self.dropout = dropout

        self.opsgrp_conv = GATConv(
            int(in_channels), int(out_channels),
            heads=num_heads, dropout=dropout, concat=concat
        )
        self.mchgrp_conv = GATConv(
            in_channels, out_channels,
            heads=num_heads, dropout=dropout, concat=concat
        )

    def forward(self, node_features, edge_index_pc, edge_index_mc):
        h_pc = F.elu(self.opsgrp_conv(
            F.dropout(node_features, p=self.dropout, training=self.training),
            edge_index_pc
        ))
        h_mc = F.elu(self.mchgrp_conv(
            F.dropout(node_features, p=self.dropout, training=self.training),
            edge_index_mc
        ))

        node_features = torch.mean(torch.stack([h_pc, h_mc]), dim=0, keepdim=False)
        return node_features

