import logging
import os
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from utils import save_config_file, accuracy, save_checkpoint
import wandb
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import normalize
import copy

torch.manual_seed(0)

class CustomImageDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, index):
        img_path = os.path.join(self.img_dir, self.annotations.iloc[index]['filename'])
        image = Image.open(img_path).convert("RGB")
        if 'class_id' in self.annotations.columns:
            label = int(self.annotations.iloc[index]['class_id'])
        else:
            label = -1
        if self.transform:
            image = self.transform(image)
        return image, label

class SimCLR(object):
    def __init__(self, *args, **kwargs):
        self.args = kwargs['args']
        self.model = kwargs['model'].to(self.args.device)
        self.model = self.model.to(memory_format=torch.channels_last)
        self.optimizer = kwargs['optimizer']
        self.scheduler = kwargs['scheduler']
        
        import time
        timestamp = time.strftime('%b%d_%H-%M-%S')
        if self.args.log_dir:
            self.writer = SummaryWriter(log_dir=os.path.join(self.args.log_dir, timestamp))
        else:
            self.writer = SummaryWriter()
        
        if self.args.enable_wandb:
            if 'WANDB_API_KEY' in os.environ:
                print(f"Found WANDB_API_KEY. Logging in...")
                wandb.login(key=os.environ['WANDB_API_KEY'])
            else:
                print("WANDB_API_KEY not found.")
            
            wandb.init(project=self.args.wandb_project, entity=self.args.wandb_entity, 
                      config=vars(self.args), dir=self.writer.log_dir)
            print(f"WandB Run URL: {wandb.run.get_url()}")
        
        logging.basicConfig(filename=os.path.join(self.writer.log_dir, 'training.log'), level=logging.DEBUG)
        self.criterion = torch.nn.CrossEntropyLoss().to(self.args.device)
        
        # MoCo initialization
        if self.args.method == 'moco':
            self.model_k = copy.deepcopy(self._get_model())
            for param in self.model_k.parameters():
                param.requires_grad = False
            self.K = 65536
            self.queue = torch.randn(self.args.out_dim, self.K).to(self.args.device)
            self.queue = F.normalize(self.queue, dim=0)
            self.queue_ptr = torch.zeros(1, dtype=torch.long).to(self.args.device)
    
    def _get_model(self):
        if isinstance(self.model, torch.nn.DataParallel):
            return self.model.module
        return self.model
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        m = 0.999
        for param_q, param_k in zip(self._get_model().parameters(), self.model_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1. - m)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr
    
    def negative_cosine_similarity(self, p, z):
        z = z.detach()
        p = F.normalize(p, dim=1)
        z = F.normalize(z, dim=1)
        return -(p * z).sum(dim=1).mean()
    
    def info_nce_loss(self, features):
        labels = torch.cat([torch.arange(self.args.batch_size) for i in range(self.args.n_views)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        labels = labels.to(self.args.device)
        
        features = F.normalize(features, dim=1)
        similarity_matrix = torch.matmul(features, features.T)
        
        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.args.device)
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
        
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
        negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
        
        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.args.device)
        
        logits = logits / self.args.temperature
        return logits, labels
    
    def compute_knn(self, epoch_counter):
        if not (self.args.knn_train_csv and self.args.knn_val_csv and self.args.knn_img_dir):
            return
        
        logging.info("Starting KNN evaluation...")
        print("Starting KNN evaluation...")
        
        transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])
        
        train_dir = os.path.join(self.args.knn_img_dir, 'train')
        val_dir = os.path.join(self.args.knn_img_dir, 'val')
        train_dataset = CustomImageDataset(csv_file=self.args.knn_train_csv, img_dir=train_dir, transform=transform)
        val_dataset = CustomImageDataset(csv_file=self.args.knn_val_csv, img_dir=val_dir, transform=transform)
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False, num_workers=self.args.workers)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=self.args.workers)
        
        original_fc = self._get_model().backbone.fc
        self._get_model().backbone.fc = torch.nn.Identity().to(self.args.device)
        self.model.eval()
        
        def get_features(loader):
            features = []
            labels = []
            with torch.no_grad():
                for images, target in tqdm(loader, desc="Extracting features"):
                    images = images.to(self.args.device)
                    output = self.model(images)
                    features.append(output.cpu().numpy())
                    labels.append(target.numpy())
            return np.concatenate(features, axis=0), np.concatenate(labels, axis=0)
        
        try:
            train_features, train_labels = get_features(train_loader)
            val_features, val_labels = get_features(val_loader)
            
            train_features_norm = normalize(train_features, norm='l2')
            val_features_norm = normalize(val_features, norm='l2')
            
            k = 20
            knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
            knn.fit(train_features_norm, train_labels)
            
            val_preds = knn.predict(val_features_norm)
            acc = accuracy_score(val_labels, val_preds)
            
            logging.info(f"KNN Validation Accuracy (k={k}): {acc * 100:.2f}%")
            print(f"KNN Validation Accuracy (k={k}): {acc * 100:.2f}%")
            
            if self.args.enable_wandb:
                wandb.log({'knn_val_accuracy': acc * 100, 'epoch': epoch_counter})
            
            if self.args.knn_test_csv:
                test_dir = os.path.join(self.args.knn_img_dir, 'test')
                test_dataset = CustomImageDataset(csv_file=self.args.knn_test_csv, img_dir=test_dir, transform=transform)
                test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=self.args.workers)
                test_features, _ = get_features(test_loader)
                test_features_norm = normalize(test_features, norm='l2')
                test_preds = knn.predict(test_features_norm)
                
                test_df = pd.read_csv(self.args.knn_test_csv)
                ids = test_df['id'] if 'id' in test_df.columns else np.arange(len(test_preds))
                submission_df = pd.DataFrame({'id': ids, 'class_id': test_preds})
                submission_path = os.path.join(self.writer.log_dir, f'submission_epoch_{epoch_counter}.csv')
                submission_df.to_csv(submission_path, index=False)
                logging.info(f"Saved submission file to {submission_path}")
                print(f"Saved submission file to {submission_path}")
        
        except Exception as e:
            logging.error(f"KNN evaluation failed: {e}")
            print(f"KNN evaluation failed: {e}")
        finally:
            self._get_model().backbone.fc = original_fc
            self.model.train()
    
    def train(self, train_loader, start_epoch=0):
        scaler = torch.amp.GradScaler('cuda', enabled=self.args.fp16_precision)
        
        save_config_file(self.writer.log_dir, vars(self.args))
        
        n_iter = start_epoch * len(train_loader)
        logging.info(f"Start SimCLR training for {self.args.epochs} epochs.")
        
        if self.args.device.type == 'cuda':
            device_name = torch.cuda.get_device_name(0)
            logging.info(f"Training with GPU: {device_name}")
            print(f"Using GPU: {device_name}")
        else:
            logging.info("Training with CPU")
            print("Using CPU")
        
        if start_epoch >= self.args.epochs:
            logging.info(f"Training already completed.")
            if self.args.knn_test_csv or self.args.knn_val_csv:
                self.compute_knn(start_epoch)
            return
        
        best_loss = float('inf')
        
        for epoch_counter in range(start_epoch, self.args.epochs):
            epoch_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch_counter+1}/{self.args.epochs}")
            
            for images, _ in pbar:
                images = torch.cat(images, dim=0)
                images = images.to(self.args.device, memory_format=torch.channels_last)
                
                with torch.amp.autocast('cuda', enabled=self.args.fp16_precision):
                    if self.args.method == 'simclr':
                        features = self.model(images)
                        logits, labels = self.info_nce_loss(features)
                        loss = self.criterion(logits, labels)
                    
                    elif self.args.method == 'simsiam':
                        batch_size = self.args.batch_size
                        x1 = images[:batch_size]
                        x2 = images[batch_size:]
                        z1 = self.model(x1)
                        z2 = self.model(x2)
                        p1 = self._get_model().predictor(z1)
                        p2 = self._get_model().predictor(z2)
                        loss = self.negative_cosine_similarity(p1, z2) / 2 + self.negative_cosine_similarity(p2, z1) / 2
                    
                    elif self.args.method == 'moco':
                        batch_size = self.args.batch_size
                        x_q = images[:batch_size]
                        x_k = images[batch_size:]
                        q = self.model(x_q)
                        q = F.normalize(q, dim=1)
                        with torch.no_grad():
                            self._momentum_update_key_encoder()
                            k = self.model_k(x_k)
                            k = F.normalize(k, dim=1)
                        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
                        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
                        logits = torch.cat([l_pos, l_neg], dim=1)
                        logits /= self.args.temperature
                        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.args.device)
                        loss = self.criterion(logits, labels)
                        self._dequeue_and_enqueue(k)
                
                self.optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
                
                epoch_loss += loss.item()
                
                if n_iter >= 10 * len(train_loader):
                    self.scheduler.step()
                
                if n_iter % self.args.log_every_n_steps == 0:
                    top1, top5 = accuracy(logits, labels, topk=(1, 5))
                    self.writer.add_scalar('loss', loss, global_step=n_iter)
                    self.writer.add_scalar('acc/top1', top1[0], global_step=n_iter)
                    self.writer.add_scalar('acc/top5', top5[0], global_step=n_iter)
                    self.writer.add_scalar('learning_rate', self.scheduler.get_last_lr()[0], global_step=n_iter)
                    
                    if self.args.enable_wandb:
                        wandb.log({
                            'loss': loss.item(),
                            'acc/top1': top1[0].item(),
                            'acc/top5': top5[0].item(),
                            'learning_rate': self.scheduler.get_last_lr()[0],
                            'epoch': epoch_counter
                        }, step=n_iter)
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                n_iter += 1
            
            epoch_loss /= len(train_loader)
            logging.debug(f"Epoch: {epoch_counter}\tLoss: {epoch_loss}")
            
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                checkpoint_name = 'checkpoint_{:04d}.pth.tar'.format(epoch_counter + 1)
                save_checkpoint({
                    'epoch': epoch_counter + 1,
                    'arch': self.args.arch,
                    'state_dict': self._get_model().state_dict(),
                    'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict(),
                }, is_best=True, filename=os.path.join(self.writer.log_dir, checkpoint_name))
                logging.info(f"Best model saved at epoch {epoch_counter + 1}")
            
            checkpoint_name = 'checkpoint_{:04d}.pth.tar'.format(epoch_counter + 1)
            save_checkpoint({
                'epoch': epoch_counter + 1,
                'arch': self.args.arch,
                'state_dict': self._get_model().state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(),
            }, is_best=False, filename=os.path.join(self.writer.log_dir, checkpoint_name))
            
            if (epoch_counter + 1) % 5 == 0:
                self.compute_knn(epoch_counter + 1)
        
        logging.info("Training has finished.")

