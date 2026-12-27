import os
import argparse
import math
import torch
import torchvision
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import ToTensor, Compose, Normalize
from tqdm import tqdm
from utils.dataloader import datainfo, dataload
import torchvision.transforms as transforms
from utils.sampler import RASampler
from utils.mix import ICAMix
from utils.losses import LabelSmoothingLoss
from models import *
from util import setup_seed
from models.create_model import create_model
from utils.medical13 import uses_medical13


def prepare_training_batch(images, labels, n_classes, args, image_mean, image_std):
    if args.icamix_mode == 'off':
        return images
    if args.icamix_mode == 'legacy':
        return ICAMix(images, labels, n_classes, args.lamb, args.dylamb)

    # The loader returns normalized tensors. Restore the original method's
    # 0–255 pixel scale, then apply the same normalization used for evaluation.
    pixels = (images * image_std + image_mean).clamp(0, 1) * 255
    mixed_pixels = ICAMix(pixels, labels, n_classes, args.lamb, args.dylamb)
    return (mixed_pixels / 255 - image_mean) / image_std


def prepare_model_input(images, standardize=False):
    if not standardize:
        return images
    variance, mean = torch.var_mean(images, dim=(-2, -1), keepdim=True, unbiased=False)
    return (images - mean) * (variance + 1e-6).rsqrt()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--max_device_batch_size', type=int, default=256)
    parser.add_argument('--base_learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    parser.add_argument('--total_epoch', type=int, default=300)
    parser.add_argument('--mask_ratio', type=float, default=0.00)
    parser.add_argument('--warmup_epoch', type=int, default=None,
                        help='Warmup epochs (default: one tenth of the run, between 1 and 10)')
    parser.add_argument('--pretrained_model_path', type=str, default=None)
    parser.add_argument('--output_model_path', type=str, default='classifier-from_scratch.pt')
    parser.add_argument('--output_model_finetuning_path', type=str, default='classifier-finetuning.pt')
    parser.add_argument('--model_path', type=str, default='model.pt')
    parser.add_argument('--model', type=str, default='vit')
    parser.add_argument('--re', default=0.25, type=float)
    parser.add_argument('--re_sh', default=0.4, type=float)
    parser.add_argument('--re_r1', default=0.3, type=float)
    parser.add_argument('--mix_prob', default=0.5, type=float)
    parser.add_argument('--alpha', default=1.0, type=float)
    parser.add_argument('--beta', default=1.0, type=float)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--data_path', default=None, type=str)
    parser.add_argument('--dataset', default='CIFAR10', choices=['CIFAR10', 'CIFAR100', 'T-IMNET', 'IMNET', 'SVHN', 'FL102', 'APTOS', 'IDRID', 'ISIC', 'CUB200', 'Indian_Pines', 'PaviaUniversity'], type=str)
    from utils.medical13 import add_arguments as add_medical13_arguments
    add_medical13_arguments(parser)
    parser.add_argument('--hsi-download', action=argparse.BooleanOptionalAction, default=True,
                        help='Download missing Indian Pines or Pavia University files')
    parser.add_argument('--hsi_mode', type=str, choices=['pixel', 'patch'], default='patch')
    parser.add_argument('--patch_size', type=int, default=None)
    parser.add_argument('--hsi_resize', type=int, default=None)
    parser.add_argument('--aa', action='store_false')
    parser.add_argument('-j', '--workers', default=2, type=int, metavar='N')
    parser.add_argument('--ra', type=int, default=3)
    parser.add_argument('--mixup', type=str, default='cmixup')
    parser.add_argument('--lamb', type=float, default=0.1)
    parser.add_argument('--dylamb', type=float, default=1)
    parser.add_argument('--icamix-mode', choices=['consistent', 'off', 'legacy'], default='consistent',
                        help='Use pixel-scale preprocessing, disable ICAMix, or apply ICAMix to normalized inputs')
    parser.add_argument('--eval-every', type=int, default=1,
                        help='Evaluate every N epochs and at the final epoch')
    parser.add_argument('--image-standardize', action='store_true',
                        help='Use the same per-image channel standardization in training and evaluation')
    parser.add_argument('--medical-online-augmentation', action='store_true',
                        help='Also apply random transforms on top of the selected medical group')
    parser.add_argument('--medical-val-fraction', type=float,
                        help='Validate on this fraction of training originals instead of the official test split')
    parser.add_argument('--magmix', action='store_true')
    parser.add_argument('--magmixup', type=str, default='class')

    args = parser.parse_args()
    if args.eval_every < 1:
        parser.error('--eval-every must be positive')
    if args.warmup_epoch is None:
        args.warmup_epoch = min(10, max(1, args.total_epoch // 10))
    prepared_medical = uses_medical13(args)
    if args.medical_val_fraction is not None and (
            not prepared_medical or not 0 < args.medical_val_fraction < 1):
        parser.error('--medical-val-fraction requires a prepared medical dataset and a fraction between 0 and 1')
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    if min(args.batch_size, args.max_device_batch_size) < 1:
        parser.error('Batch sizes must be positive')

    setup_seed(args.seed)

    batch_size = args.batch_size    
    load_batch_size = min(args.max_device_batch_size, batch_size)

    assert batch_size % load_batch_size == 0

    data_info = datainfo(args)

    normalize = [transforms.Normalize(mean=data_info['stat'][0], std=data_info['stat'][1])]
    online_aug = not prepared_medical or args.medical_online_augmentation
    augmentations = [transforms.Resize(data_info['img_size'])]
    if online_aug:
        augmentations += [transforms.RandomHorizontalFlip(),
                          transforms.RandomCrop(data_info['img_size'], padding=4)]
    if online_aug and args.aa:
        if 'CIFAR' in args.dataset:
            from utils.autoaug import CIFAR10Policy
            augmentations += [CIFAR10Policy()]
        elif 'SVHN' in args.dataset:
            from utils.autoaug import SVHNPolicy
            augmentations += [SVHNPolicy()]
        else:
            from utils.autoaug import ImageNetPolicy
            augmentations += [ImageNetPolicy()]
    augmentations += [transforms.ToTensor(), *normalize]
    if online_aug and args.re > 0:
        from utils.random_erasing import RandomErasing
        augmentations += [RandomErasing(probability=args.re, sh=args.re_sh, r1=args.re_r1, mean=data_info['stat'][0])]
    augmentations = transforms.Compose(augmentations)

    train_dataset, val_dataset = dataload(args, augmentations, normalize, data_info)
    epoch_samples = int(len(train_dataset) * args.ra)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, num_workers=args.workers, pin_memory=True,
        batch_sampler=RASampler(len(train_dataset), load_batch_size, 1, args.ra, shuffle=True,
                                drop_last=epoch_samples >= load_batch_size))
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=load_batch_size, shuffle=False, pin_memory=True, num_workers=args.workers)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    image_mean, image_std = (
        torch.as_tensor(values, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        for values in data_info['stat']
    )
    if args.model == 'vit':
        if args.pretrained_model_path is not None:
            model = torch.load(os.path.join(os.getcwd(), 'save-pretrain'+'-mr'+str(args.mask_ratio*100))+'/'+args.dataset+'-'+args.model_path, map_location='cpu')
            writer = SummaryWriter(os.path.join('logs'+'-mr'+str(args.mask_ratio*100), args.dataset, 'funetuning-cls'))
            save_path = os.path.join(os.getcwd(), 'save-funetuning'+'-mr'+str(args.mask_ratio*100))
            if save_path:
                os.makedirs(save_path, exist_ok=True)
        else:
            if args.dataset in ['T-IMNET', 'Indian_Pines', 'PaviaUniversity']:
                model = create_model(data_info['img_size'], data_info['n_classes'], args).to(device)
            elif args.dataset in ['APTOS', 'IDRID', 'ISIC', 'FL102', 'CUB200']:
                model = create_model(data_info['img_size'], data_info['n_classes'], args).to(device)
            else:
                model = create_model(data_info['img_size'], data_info['n_classes'], args).to(device)
            if args.magmix:
                writer = SummaryWriter(os.path.join('logs-mix', args.dataset, args.mixup+'-magmix-scratch-cls-'+args.magmixup+'-bz'+str(args.batch_size)))
            else:
                writer = SummaryWriter(os.path.join('logs-mix', args.dataset, args.mixup+'-scratch-cls-'+args.magmixup+'-bz'+str(args.batch_size)))
            save_path = os.path.join(os.getcwd(), 'save-scratch')
            if save_path:
                os.makedirs(save_path, exist_ok=True)
    elif args.model == 'swin':
        model = create_model(data_info['img_size'], data_info['n_classes'], args).to(device)
        if args.magmix:
            writer = SummaryWriter(os.path.join('logs-swin-mix', args.dataset, args.mixup+'-magmix-scratch-cls-'+args.magmixup+'-bz'+str(args.batch_size)))
        else:
            writer = SummaryWriter(os.path.join('logs-swin-mix', args.dataset, args.mixup+'-scratch-cls-'+args.magmixup+'-bz'+str(args.batch_size)))
        save_path = os.path.join(os.getcwd(), 'save-scratch-swin')
        if save_path:
            os.makedirs(save_path, exist_ok=True)
    elif 'resnet' in args.model:
        model = create_model(data_info['img_size'], data_info['n_classes'], args).to(device)
        if args.magmix:
            writer = SummaryWriter(os.path.join('logs-res-mixup', args.dataset, args.mixup+'-magmix-scratch-cls-'+args.magmixup+'-bz'+str(args.batch_size)))
        else:
            writer = SummaryWriter(os.path.join('logs-res-mixup', args.dataset, args.mixup+'-scratch-cls-'+args.magmixup+'-bz'+str(args.batch_size)))
        save_path = os.path.join(os.getcwd(), 'save-scratch-res')
        if save_path:
            os.makedirs(save_path, exist_ok=True)

    model.icamix_image_standardize = args.image_standardize
    loss_fn = torch.nn.CrossEntropyLoss()

    optim = torch.optim.AdamW(model.parameters(), lr=args.base_learning_rate * args.batch_size / 256, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    lr_func = lambda epoch: min((epoch + 1) / (args.warmup_epoch + 1e-8), 0.5 * (math.cos(epoch / args.total_epoch * math.pi) + 1))
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_func, verbose=True)

    best_val_acc = 0
    optim.zero_grad()

    for e in range(args.total_epoch):
        model.train()
        train_loss = train_acc = 0.0
        pending_samples = 0
        for batch_index, (img, label) in enumerate(tqdm(train_dataloader), 1):
            img = img.to(device)
            label = label.to(device)
            img = prepare_training_batch(img, label, data_info['n_classes'], args, image_mean, image_std)
            img = prepare_model_input(img, args.image_standardize)
            output = model(img)
            loss = loss_fn(output, label) 
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite training loss at epoch {e + 1}, batch {batch_index}')
            n = label.size(0)
            if load_batch_size == batch_size:
                loss.backward()
            else:
                (loss * n).backward()
            pending_samples += n
            if pending_samples >= batch_size or batch_index == len(train_dataloader):
                if load_batch_size < batch_size:
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.div_(pending_samples)
                optim.step()
                optim.zero_grad()
                pending_samples = 0
            train_loss += loss.item()
            train_acc += (output.argmax(dim=-1) == label).float().mean().item()
        lr_scheduler.step()
        avg_train_loss = train_loss / len(train_dataloader)
        avg_train_acc = train_acc / len(train_dataloader)
        print(f'In epoch {e}, average training loss is {avg_train_loss}, average training acc is {avg_train_acc}.')
        if (e + 1) % args.eval_every != 0 and e + 1 != args.total_epoch:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = val_acc = 0.0
            for img, label in tqdm(iter(val_dataloader)):
                img = img.to(device)
                label = label.to(device)
                logits = model(prepare_model_input(img, args.image_standardize))
                loss = loss_fn(logits, label)
                val_loss += loss.item()
                val_acc += (logits.argmax(dim=-1) == label).float().mean().item()
            avg_val_loss = val_loss / len(val_dataloader)
            avg_val_acc = val_acc / len(val_dataloader)
            print(f'In epoch {e}, average validation loss is {avg_val_loss}, average validation acc is {avg_val_acc}.')
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            print(f'saving best model with acc {best_val_acc} at {e} epoch!')
            if args.pretrained_model_path is not None:
                torch.save(model, save_path+'/'+args.dataset+'-'+args.output_model_finetuning_path)
            else:
                torch.save(model, save_path+'/'+args.dataset+'-'+args.output_model_path)
        writer.add_scalars('cls/loss', {'train': avg_train_loss, 'val': avg_val_loss}, global_step=e)
        writer.add_scalars('cls/acc', {'train': avg_train_acc, 'val': avg_val_acc}, global_step=e)
