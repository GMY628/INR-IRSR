"""Train INR-IISR and select the best checkpoint by validation PSNR."""
import argparse
import copy
import csv
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from iisr import IISR
from iisr.data import Patches, PatchBatches, files
from iisr.evaluation import evaluate, means, load_parameters


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/train-m3fd-bicubic.json"))
    p.add_argument("--train")
    p.add_argument("--val")
    p.add_argument("--out", type=Path, default=Path("save/rdn-iisr"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reconfigure", action="store_true",
                   help="Apply new training settings while retaining model and AdamW moments")
    p.add_argument("--resume-lr", type=float, help="Override the restored optimizer learning rate")
    p.add_argument("--grad-clip", type=float, help="Maximum global gradient norm (default 1.0)")
    p.add_argument("--epochs", type=int, help="Total number of epochs including resumed epochs")
    args = p.parse_args()
    if args.reconfigure and not args.resume:
        p.error("--reconfigure requires --resume")
    if args.resume_lr is not None and (not args.resume or not 0 < args.resume_lr < math.inf):
        p.error("--resume-lr requires --resume and a positive finite rate")
    if args.grad_clip is not None and not 0 < args.grad_clip < math.inf:
        p.error("--grad-clip must be positive and finite")
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.train:
        cfg["train_dataset"] = args.train
    if args.val:
        cfg["val_dataset"] = args.val
    data = Patches(cfg["train_dataset"], **cfg["data"])
    val = files(cfg["val_dataset"])
    if {x.resolve() for x in data.paths}.intersection(x.resolve() for x in val):
        p.error("Training and validation image paths overlap")
    prefix = "val"
    mix = cfg.get("patch_mix")
    batches = (dict(batch_sampler=PatchBatches(data, cfg["batch_size"], **mix))
               if mix else dict(batch_size=cfg["batch_size"], shuffle=True))
    loader = DataLoader(data, **batches,
                        num_workers=args.workers, pin_memory=args.device.startswith("cuda"))
    args.out.mkdir(parents=True, exist_ok=True)
    last = args.out / "epoch-last.pth"
    if last.exists() and not args.resume:
        p.error("Checkpoint exists. Use --resume or a different --out.")
    torch.manual_seed(cfg["seed"])
    model = IISR(**cfg["model"]).to(args.device)
    if cfg.get("pretrained") and not args.resume:
        initial = torch.load(cfg["pretrained"], map_location="cpu", weights_only=True)
        if "config" in initial and initial["config"]["model"] != cfg["model"]:
            p.error("Pretrained architecture mismatch")
        load_parameters(model, initial)
        print(f"Loaded {cfg['pretrained']}", flush=True)
        del initial
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = cfg.get("multi_step_lr")
    accumulation = cfg.get("accumulation_steps", 1)
    decay = cfg.get("ema_decay", 0.)
    if not isinstance(accumulation, int) or accumulation < 1 or not 0 <= decay < 1:
        p.error("Invalid accumulation_steps or ema_decay")
    ema = copy.deepcopy(model).eval().requires_grad_(False) if decay else None
    start, best = 0, -float("inf")
    mse_weight = cfg.get("mse_weight", 0.)
    if cfg.get("pretrained") and not args.resume:
        base = ema if ema is not None else model
        best, base_ssim, _ = means(evaluate(base.eval(), val, cfg["val_scale"], cfg["chunk"]))
        print(f"Initial validation PSNR={best} SSIM={base_ssim}", flush=True)
        checkpoint(args.out / "epoch-best.pth", dict(config=cfg, epoch=0, model=base.state_dict()))
    clip = 1.0
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != cfg and not args.reconfigure:
            p.error("Config changed. Use --resume --reconfigure to explicitly apply new settings.")
        for key in ("model", "train_dataset", "val_dataset", "val_scale"):
            if state["config"][key] != cfg[key]:
                p.error(f"Cannot change {key} on resume")
        model.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state.get("ema", state["model"]))
        opt.load_state_dict(state["optimizer"])
        start, best = state["epoch"], state["best"]
        if args.reconfigure:
            milestones = schedule["milestones"] if schedule else []
            factor = schedule["gamma"] ** sum(m <= start for m in milestones) if schedule else 1
            for group in opt.param_groups:
                group.update(lr=cfg["lr"] * factor, initial_lr=cfg["lr"],
                             weight_decay=cfg["weight_decay"])
        clip = state.get("grad_clip", clip)
        if args.resume_lr is not None:
            for group in opt.param_groups:
                group["lr"] = args.resume_lr
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, **schedule) if schedule else None
    if args.resume:
        if scheduler:
            if args.reconfigure:
                scheduler.last_epoch = start
            else:
                scheduler.load_state_dict(state["scheduler"])
        del state
    if args.grad_clip is not None:
        clip = args.grad_clip

    end = args.epochs if args.epochs is not None else cfg["epochs"]
    if end <= start or min(cfg["epoch_val"], cfg["epoch_save"]) <= 0:
        p.error("Check --epochs and checkpoint intervals")
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    print(f"train_images={len(data)} {prefix}_images={len(val)}", flush=True)
    print(f"starting epoch={start+1} lr={opt.param_groups[0]['lr']} "
          f"wd={opt.param_groups[0]['weight_decay']} batch={cfg['batch_size']} "
          f"accumulation={accumulation} EMA={decay} degradation={data.degradation} "
          f"schedule={schedule}", flush=True)
    for epoch in range(start + 1, end + 1):
        random.seed(cfg["seed"] + epoch)
        torch.manual_seed(cfg["seed"] + epoch)
        model.train()
        rate = opt.param_groups[0]["lr"]
        total = total_mse = 0.
        patch_counts = {}
        max_norm = 0.
        for step, batch in enumerate(loader, 1):
            where = f"epoch={epoch} batch={step}/{len(loader)} lr={rate:g}"
            for name, value in zip(("LR", "xy", "cell", "HR"), batch):
                if not torch.isfinite(value).all():
                    raise FloatingPointError(f"Non-finite {name} input at {where}")
            lr, xy, cell, gt = (t.to(args.device, non_blocking=True) for t in batch)
            if (step - 1) % accumulation == 0:
                opt.zero_grad(set_to_none=True)
                group_size = min(accumulation * cfg["batch_size"],
                                 len(data) - (step - 1) * cfg["batch_size"])
            patch_counts[lr.size(-1)] = patch_counts.get(lr.size(-1), 0) + lr.size(0)
            pred = model(lr, xy, cell)
            l1 = torch.nn.functional.l1_loss(pred, gt)
            mse = torch.nn.functional.mse_loss(pred, gt) if mse_weight else None
            loss = l1 + mse_weight * mse if mse_weight else l1
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite model loss at {where}")
            total += l1.item() * lr.size(0)
            if mse_weight:
                total_mse += mse.item() * lr.size(0)
            (loss * (lr.size(0) / group_size)).backward()
            if step % accumulation and step != len(loader):
                continue
            try:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            except RuntimeError as exc:
                if "non-finite" not in str(exc):
                    raise
                bad = [name for name, param in model.named_parameters()
                       if param.grad is not None and not torch.isfinite(param.grad).all()]
                raise FloatingPointError(
                    f"Non-finite gradient norm at {where}, parameters={bad[:5]}"
                ) from exc
            max_norm = max(max_norm, norm.item())
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for target, source in zip(ema.parameters(), model.parameters()):
                        target.lerp_(source, 1 - decay)
        if scheduler:
            scheduler.step()
        evaluated = ema if ema is not None else model
        state = dict(config=cfg, epoch=epoch, model=evaluated.state_dict())
        psnr = ssim = None
        if val and (epoch % cfg["epoch_val"] == 0 or epoch == end):
            rows = evaluate(evaluated.eval(), val, cfg["val_scale"], cfg["chunk"])
            psnr, ssim, _ = means(rows)
            if math.isnan(psnr) or not math.isfinite(ssim):
                raise FloatingPointError(f"Non-finite validation metrics at epoch {epoch}")
            if psnr > best:
                best = psnr
                checkpoint(args.out / "epoch-best.pth", state)
        if epoch % cfg["epoch_save"] == 0 or epoch == end:
            checkpoint(args.out / f"epoch-{epoch}.pth", state)
        if ema is not None:
            state["ema"] = state["model"]
            state["model"] = model.state_dict()
        checkpoint(last, dict(state, optimizer=opt.state_dict(), best=best, grad_clip=clip,
                              scheduler=scheduler.state_dict() if scheduler else None))
        avg = total / len(data)
        avg_mse = total_mse / len(data)
        combined = avg + mse_weight * avg_mse
        log_path = args.out / "log.csv"
        new_log = epoch == 1 or not log_path.exists()
        with log_path.open("w" if new_log else "a", newline="") as f:
            writer = csv.writer(f)
            if new_log:
                writer.writerow(["epoch", "lr", "L1", f"{prefix}_PSNR", f"{prefix}_SSIM"] +
                                (["MSE"] if mse_weight else []) +
                                (["loss"] if mse_weight else []))
            writer.writerow([epoch, rate, avg, psnr, ssim] +
                            ([avg_mse] if mse_weight else []) +
                            ([combined] if mse_weight else []))
        print(f"epoch={epoch}/{end} lr={rate:g} L1={avg:.7f} {prefix}_PSNR={psnr} {prefix}_SSIM={ssim} "
              f"max_grad_norm={max_norm:.4g} clip={clip:g} loss={combined:.7f} patches={patch_counts}",
              flush=True)


if __name__ == "__main__":
    main()
