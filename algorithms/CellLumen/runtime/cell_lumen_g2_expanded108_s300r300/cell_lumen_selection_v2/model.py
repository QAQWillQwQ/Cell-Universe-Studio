"""Local relation message passing; no target-conditioned forward operations."""
import torch
from torch import nn

def mlp(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))

class SelectionModel(nn.Module):
    def __init__(self,node_dim,frame_dim,edge_dim,width=32,rounds=2):
        super().__init__();self.width=width;self.rounds=rounds
        self.node=mlp(node_dim,width,width)
        self.edge=mlp(edge_dim,width,width)
        self.messages=nn.ModuleList([mlp(3*width,width,width) for _ in range(rounds)])
        self.updates=nn.ModuleList([mlp(2*width,width,width) for _ in range(rounds)])
        self.context=mlp(2*width+frame_dim,width,width)
        self.foreground=mlp(2*width+node_dim,width,1)
        self.residual=mlp(2*width+node_dim,width,1)
        self.quality=mlp(2*width+node_dim,width,1)
        self.affinity=mlp(4*width,width,1)
        self.ownership=mlp(4*width,width,1)
        self.selection=mlp(2*width+node_dim,width,1)

    def forward(self,x,context,edge_x,edges):
        z=self.node(x);e=self.edge(edge_x);a=edges[:,0];b=edges[:,1]
        # Every geometric edge participates, including unsupervised edges.
        for message,update in zip(self.messages,self.updates):
            incoming=torch.zeros_like(z);degree=z.new_zeros((len(z),1))
            ab=message(torch.cat([z[a],z[b],e],1));ba=message(torch.cat([z[b],z[a],e],1))
            incoming.index_add_(0,a,ab);incoming.index_add_(0,b,ba)
            ones=z.new_ones((len(edges),1));degree.index_add_(0,a,ones);degree.index_add_(0,b,ones)
            z=z+update(torch.cat([z,incoming/degree.clamp_min(1)],1))
        c=self.context(torch.cat([z.mean(0),z.amax(0),context]))
        nodes=torch.cat([z,c.expand(len(z),-1),x],1)
        pairs=torch.cat([(z[a]+z[b])/2,torch.abs(z[a]-z[b]),e,c.expand(len(e),-1)],1)
        return {'foreground':self.foreground(nodes).flatten(),
                'residual':self.residual(nodes).flatten(),
                'quality':self.quality(nodes).flatten(),
                'affinity':self.affinity(pairs).flatten(),
                'ownership':self.ownership(pairs).flatten(),
                'selection':self.selection(nodes).flatten()}
