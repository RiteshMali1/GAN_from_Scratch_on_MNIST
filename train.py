"""Train a vanilla GAN on the official MNIST training split."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from gan.models import Generator, Discriminator, init_weights
from gan.visuals import grid_image, save_loss_plot, save_evolution

FIELDS = ['epoch','g_loss','d_loss','d_real_loss','d_fake_loss','d_real_prob','d_fake_prob','seconds']

def train(epochs=30, batch_size=128, latent_dim=100, lr=0.0002, seed=42,
          sample_every=5, output='outputs', data_dir='data', device='auto', limit=0):
    if epochs < 1 or batch_size < 2 or latent_dim < 2 or sample_every < 1 or lr <= 0 or limit < 0 or limit == 1:
        raise ValueError('Invalid training parameters. Batch size and latent dimension must be at least 2.')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    if (out/'history.csv').exists() or (out/'checkpoint.pt').exists() or any((out/'samples').glob('epoch_*.png')):
        raise FileExistsError(f'{out} already contains a run. Choose a new --output folder or archive the previous run.')
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,), (.5,))])
    ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    if limit:
        indices = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed)).tolist()[:limit]
        ds = Subset(ds, indices)
    effective_batch = min(batch_size, len(ds))
    loader = DataLoader(ds, batch_size=effective_batch, shuffle=True, drop_last=True, num_workers=0,
                        pin_memory=(device.type=='cuda'), generator=torch.Generator().manual_seed(seed))
    G, D = Generator(latent_dim).to(device), Discriminator().to(device)
    G.apply(init_weights); D.apply(init_weights)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(.5,.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(.5,.999))
    criterion = nn.BCEWithLogitsLoss()
    fixed = torch.randn(64, latent_dim, generator=torch.Generator().manual_seed(seed+1)).to(device)
    samples = out/'samples'; samples.mkdir(exist_ok=True)
    config = dict(epochs=epochs,batch_size=effective_batch,latent_dim=latent_dim,lr=lr,seed=seed,
                  sample_every=sample_every,device=str(device),dataset='MNIST',dataset_size=len(ds),
                  images_per_epoch=len(loader)*effective_batch,limited_run=bool(limit),torch_version=str(torch.__version__))
    (out/'config.json').write_text(json.dumps(config,indent=2))
    history = []
    def save_sample(epoch):
        G.eval()
        with torch.no_grad(): img = grid_image(G(fixed))
        img.save(samples/f'epoch_{epoch:04d}.png'); G.train()
    save_sample(0)
    print(f'Device: {device} | MNIST training images: {len(ds)} | Batches: {len(loader)}',flush=True)
    for epoch in range(1,epochs+1):
        start=time.monotonic(); totals=np.zeros(6); count=0
        G.train(); D.train()
        for real,_ in loader:
            real=real.to(device,non_blocking=True); b=real.shape[0]
            ones=torch.ones(b,1,device=device); zeros=torch.zeros_like(ones)
            # Discriminator: minimize BCE on real and detached generated images.
            opt_d.zero_grad(set_to_none=True)
            fake=G(torch.randn(b,latent_dim,device=device))
            real_logits=D(real); fake_logits=D(fake.detach())
            real_loss=criterion(real_logits,ones); fake_loss=criterion(fake_logits,zeros)
            d_loss=(real_loss+fake_loss)/2
            d_loss.backward(); opt_d.step()
            # Generator: non-saturating BCE against real targets. Freeze D weights.
            D.requires_grad_(False); opt_g.zero_grad(set_to_none=True)
            fake=G(torch.randn(b,latent_dim,device=device))
            g_loss=criterion(D(fake),ones)
            g_loss.backward(); opt_g.step(); D.requires_grad_(True)
            totals += b*np.array([g_loss.item(),d_loss.item(),real_loss.item(),fake_loss.item(),
                                  real_logits.detach().sigmoid().mean().item(),fake_logits.detach().sigmoid().mean().item()])
            count+=b
        values=totals/count
        row=dict(zip(FIELDS,[epoch,*map(float,values),round(time.monotonic()-start,2)])); history.append(row)
        with (out/'history.csv.tmp').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); writer.writerows(history)
        (out/'history.csv.tmp').replace(out/'history.csv')
        if epoch % sample_every == 0 or epoch == epochs: save_sample(epoch)
        checkpoint=dict(epoch=epoch,latent_dim=latent_dim,generator=G.state_dict(),discriminator=D.state_dict(),
                        config=config)
        torch.save(checkpoint,out/'checkpoint.tmp'); (out/'checkpoint.tmp').replace(out/'checkpoint.pt')
        save_loss_plot(history,out/'loss_curves.png'); save_evolution(samples,out/'epoch_evolution.png')
        print(f"Epoch {epoch:03d}/{epochs} | G {row['g_loss']:.4f} | D {row['d_loss']:.4f} | {row['seconds']:.1f}s",flush=True)
    return history

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--latent-dim',type=int,default=100); p.add_argument('--lr',type=float,default=.0002)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--sample-every',type=int,default=5)
    p.add_argument('--output',default='outputs'); p.add_argument('--data-dir',default='data')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--limit',type=int,default=0,help='Optional subset for smoke testing only; 0 = full MNIST')
    train(**vars(p.parse_args()))

if __name__=='__main__': main()
