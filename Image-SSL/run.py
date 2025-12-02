import argparse
import torch
import torch.backends.cudnn as cudnn
from torchvision import models
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
from models.resnet_simclr import ResNetSimCLR
from models.dinov2_simclr import DINOv2SimCLR
from simclr import SimCLR

model_names = sorted(name for name in models.__dict__
                     if name.islower() and not name.startswith("__")
                     and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch SimCLR')
parser.add_argument('-data', metavar='DIR', default='/scratch/yj3076/content/data',
                    help='path to dataset')
parser.add_argument('-dataset-name', default='local',
                    help='dataset name', choices=['local'])
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet50',
                    choices=model_names + ['dinov2_vits14', 'dinov2_vitb14'],
                    help='model architecture')
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 8)')
parser.add_argument('--epochs', default=200, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N', help='mini-batch size')
parser.add_argument('--lr', '--learning-rate', default=0.0003, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('--seed', default=420, type=int,
                    help='seed for initializing training.')
parser.add_argument('--disable-cuda', action='store_true',
                    help='Disable CUDA')
parser.add_argument('--fp16-precision', action='store_true',
                    help='Whether or not to use 16-bit precision GPU training.')
parser.add_argument('--out_dim', default=128, type=int,
                    help='feature dimension (default: 128)')
parser.add_argument('--log-every-n-steps', default=100, type=int,
                    help='Log every n steps')
parser.add_argument('--temperature', default=0.07, type=float,
                    help='softmax temperature (default: 0.07)')
parser.add_argument('--n-views', default=2, type=int, metavar='N',
                    help='Number of views for contrastive learning training.')
parser.add_argument('--gpu-index', default=0, type=int, help='Gpu index.')
parser.add_argument('--log-dir', default='/scratch/yj3076/logs/runs_SSL',
                    help='Directory to save logs and checkpoints')
parser.add_argument('--enable-wandb', action='store_true',
                    help='Enable logging to Weights & Biases')
parser.add_argument('--wandb-project', default='ssl-training',
                    help='Weights & Biases project name')
parser.add_argument('--wandb-entity', default='yashj3291-new-york-university',
                    help='Weights & Biases entity (username or team name)')
parser.add_argument('--resume-from-checkpoint', default=None, type=str,
                    help='Path to checkpoint to resume from')
parser.add_argument('--start-epoch', default=0, type=int,
                    help='Manual epoch number (useful on restarts)')
parser.add_argument('--method', default='simclr', choices=['simclr', 'moco', 'simsiam'],
                    help='Self-supervised learning method to use')
parser.add_argument('--optimizer', default='adam', choices=['adam', 'sgd'],
                    help='Optimizer to use (default: adam)')

def main():
    args = parser.parse_args()
    assert args.n_views == 2, "Only two view training is supported. Please use --n-views 2."
    
    # Check if gpu training is available
    if not args.disable_cuda and torch.cuda.is_available():
        args.device = torch.device('cuda')
        cudnn.deterministic = True
        cudnn.benchmark = True
    else:
        args.device = torch.device('cpu')
        args.gpu_index = -1
    
    # Load dataset
    dataset = ContrastiveLearningDataset(args.data)
    train_dataset = dataset.get_dataset(args.dataset_name, args.n_views)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True)
    
    # Create model - SUPPORT BOTH RESNET AND DINOV2
    use_predictor = (args.method == 'simsiam')
    
    if 'dinov2' in args.arch:
        print(f"Creating DINOv2 model: {args.arch}")
        model = DINOv2SimCLR(model_name=args.arch, out_dim=args.out_dim, use_predictor=use_predictor)
    else:
        print(f"Creating ResNet model: {args.arch}")
        model = ResNetSimCLR(base_model=args.arch, out_dim=args.out_dim, use_predictor=use_predictor)
    
    model = model.to(args.device)
    
    # Calculate total steps
    total_steps = len(train_loader) * args.epochs
    
    # Optimizer
    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                   momentum=0.9, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), args.lr,
                                    weight_decay=args.weight_decay)
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=0, last_epoch=-1)
    
    # Resume from checkpoint if provided
    start_epoch = args.start_epoch
    if args.resume_from_checkpoint and os.path.exists(args.resume_from_checkpoint):
        print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        checkpoint = torch.load(args.resume_from_checkpoint, map_location=args.device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch']
        print(f"Resumed from epoch {start_epoch}")
    
    # Train
    simclr = SimCLR(model=model, optimizer=optimizer, scheduler=scheduler, args=args)
    simclr.train(train_loader, start_epoch=start_epoch)

if __name__ == "__main__":
    main()
