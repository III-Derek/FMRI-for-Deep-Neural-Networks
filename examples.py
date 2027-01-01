"""Reproduce the three example networks. No training is needed to open the viewer."""
import json
from pathlib import Path
import torch
from torch import nn
from sklearn.datasets import load_digits
from export_model import convert


def fit(net,x,y,steps,lr):
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss=nn.functional.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
    net.append(nn.Softmax(dim=1))
    return net.eval()


def build():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    x=torch.rand(1200,3)
    y=(x.sum(1)>1.5).long()
    torch.manual_seed(22)
    a=fit(nn.Sequential(nn.Linear(3,4),nn.Sigmoid(),nn.Linear(4,4),nn.Sigmoid(),
                        nn.Linear(4,2)),x,y,95,.045)
    # Two intertwined spiral arms.
    r=torch.linspace(.05,1,400)
    theta=5*r
    points=torch.stack([r*theta.cos(),r*theta.sin()],dim=1)
    xx=torch.cat([points,-points])
    yy=torch.arange(2).repeat_interleave(len(points))
    deep=nn.Sequential()
    for width in [2]+[7]*8:
        deep.append(nn.Linear(width,7)).append(nn.Tanh())
    deep.append(nn.Linear(7,2))
    b=fit(deep,xx,yy,500,.012)
    images,targets=load_digits(return_X_y=True)
    digits=torch.tensor(images,dtype=torch.float32).reshape(-1,1,8,8)/16
    c=fit(nn.Sequential(nn.Conv2d(1,4,3),nn.ReLU(),nn.MaxPool2d(2),
                        nn.Flatten(),nn.Linear(36,16),nn.ReLU(),nn.Linear(16,10)),
          digits,torch.tensor(targets),180,.025)
    sample=digits[3]
    return [
        convert(a,[3],'Threshold classifier',['Low','High'],[.85,.22,.49]),
        convert(b,[2],'Deep spiral',['Arm A','Arm B'],[.4,-.68]),
        convert(c,[1,8,8],'Digit CNN',list('0123456789'),sample)
    ]


if __name__=='__main__':
    models=build()
    path=Path(__file__).with_name('models.json')
    path.write_text(json.dumps(models, separators=(',',':')))
