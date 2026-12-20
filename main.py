import os
import gc
import sys
import csv
import tqdm
import json
import torch
import lpips
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

from PIL import Image
from pathlib import Path

from tools import *
from attack_algorithm.MOOattack import MOOattack
from problem.problem import AdversarialProblemEvox
from attack_algorithm.normattack import load_attack


plt.rcParams["font.family"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Times New Roman"
plt.rcParams["mathtext.it"] = "Times New Roman:italic"
plt.rcParams["mathtext.bf"] = "Times New Roman:bold"

datasets = ["AID", "RSSCN7"]
dataset_to_num_classes = {"AID": 30, "RSSCN7": 7}

image_height = 224
image_width = 224

test_models_cnn = ["mobilenet_v2", "resnet50", "densenet121", "resnext50_32x4d", "regnet_x_400mf"]
test_models_mlp = ["mixer_b16_224", "resmlp_12_224"]
test_models_vit = ["vit_base_patch16_224", "swin_tiny_patch4_window7_224", "deit3_small_patch16_224"]

moo_attack_algorithms = ["FRMO", "IBEA", "LMOCSO", "MOEAD", "NSGA2"]
attack_algorithms_to_params = {
    "FRMO": {"rho": 0.7, "beta": 1.5, "lambda_m": 0.5, "gamma": 0.75, "inner_iters": 10, "max_iter": 20, "alpha": 1.6/255, "momentum_decay": 1.0},
    "IBEA": None,
    "LMOCSO": None,
    "MOEAD": None,
    "NSGA2": None,
    "others": {"alpha": 1.6/255, "momentum_decay": 1.0}
}


def get_args() -> argparse.Namespace:
    
    parser = argparse.ArgumentParser(description="Generating transferable adversarial examples on RS datasets")
    
    parser.add_argument("--dataset", default="AID", type=str, choices=datasets, help="")
    parser.add_argument("--dataset_dir", default="/data2/LADA/dataset", type=str, help="")
    parser.add_argument("--surrogate_model", default="resnet50", type=str, help="")
    parser.add_argument("--pretrained_models_dir", default="/data1/public/RS/pretrained_models", type=str, help="")
    parser.add_argument("--algo_name", default="FRMO", type=str, help="")
    parser.add_argument("--algo_params", default=None, type=str, help="")
    parser.add_argument("--epsilon", default=16/255, type=float, help="")
    parser.add_argument("--pop_size", default=20, type=int, help="")
    parser.add_argument("--num_gen", default=10, type=int, help="")
    parser.add_argument("--num_attack_images", default=-1, type=int, help="")
    parser.add_argument("--batch_size", default=32, type=int, help="")
    parser.add_argument("--test_images_file", default=None, type=str, help="")
    parser.add_argument("--output_dir", default="/data2/pengfei/RS_Attack/time", type=str, help="")
    parser.add_argument("--GPU_ID", default="2", type=str, help="")
    parser.add_argument("--note", default=None, type=str, help="")
    parser.add_argument("--eval", action="store_true", help="")
    
    return parser.parse_args()


def main() -> None:
    
    args = get_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.GPU_ID
    device = torch.device("cuda")

    if args.algo_params is not None:
        try:
            algo_params = json.loads(args.algo_params)
            algo_params_str = "_".join([f"{k}_{v}" for k, v in sorted(algo_params.items())])
        except (json.JSONDecodeError, TypeError):
            raise ValueError(f"\n[Error] Invalid --algo_params JSON: {args.algo_params}")
        if args.algo_name in moo_attack_algorithms:
            moo_attack_flag = 1
        else:
            moo_attack_flag = 0
    else:
        if args.algo_name in moo_attack_algorithms:
            moo_attack_flag = 1
            algo_params = attack_algorithms_to_params[args.algo_name]
        else:
            moo_attack_flag = 0
            algo_params = attack_algorithms_to_params["others"]
        if algo_params is not None:
            algo_params_str = "_".join([f"{k}_{v}" for k, v in sorted(algo_params.items())])
        else:
            algo_params_str = "None"
    
    note_str = "" if args.note is None else args.note
    num_attack_images = args.num_attack_images if args.num_attack_images >= 0 else "all"
    
    if moo_attack_flag == 1:
        file_dir = f"pop{args.pop_size}_gen{args.num_gen}_attack{num_attack_images}_note_{note_str}"
    else:
        file_dir = f"epoch{args.num_gen}_attack{num_attack_images}_note_{note_str}"
        
    output_dir = Path(args.output_dir) / "results_attacks" / args.dataset / args.surrogate_model / args.algo_name / algo_params_str / file_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    args.test_images_file = Path("./RS_Attack/dataset_exp") / f"{args.dataset}_test.txt" if args.test_images_file is None else args.test_images_file

    test_dataset = TestDataset(dataset_dir=Path(args.dataset_dir), test_images_file=Path(args.test_images_file),
                               image_height=image_height, image_width=image_width)
    dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    attack_limit = args.num_attack_images if args.num_attack_images >= 0 else len(test_dataset)

    if not args.eval:
            
        surrogate_model = load_single_model(model_name=args.surrogate_model, pretrained_models_dir=Path(args.pretrained_models_dir),
                                            dataset_name=args.dataset, dataset_to_num_classes=dataset_to_num_classes)  # single model
        surrogate_model = surrogate_model.eval().to(device)  # to GPU
        
        if moo_attack_flag == 0:
            attacker = load_attack(args, model=surrogate_model, epsilon=args.epsilon, epoch=args.num_gen, alpha=algo_params["alpha"], decay=algo_params["momentum_decay"])
        
        lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device)
        
        num_attack = 0
        pbar = tqdm.tqdm(total=attack_limit, ncols=150, file=sys.stdout)
        
        for images, labels, file_names in dataloader:
            
            # images : torch.Tensor (batch_size, C, H, W)
            # labels : torch.Tensor (batch_size,)
            # file_names : tuple[str] (batch_size,)
            
            if num_attack >= attack_limit: break
            
            num_remaining = attack_limit - num_attack
            
            if len(file_names) > num_remaining:
                image = images[:num_remaining]
                label = labels[:num_remaining]
                file_name = file_names[:num_remaining]
                num_attack = num_attack + num_remaining
            else:
                image = images
                label = labels
                file_name = file_names
                num_attack = num_attack + len(file_name)
            
            image = image.to(device)  # to GPU
            label = label.to(device)  # to GPU

            if moo_attack_flag == 1:
                
                image_name = Path(file_name[0]).stem
                adv_exps_dir = output_dir / image_name
                
                if (adv_exps_dir / "done.txt").exists():
                    pbar.update(len(file_name))
                    continue
                
                adv_exps_dir.mkdir(parents=True, exist_ok=True)
                
                problem = AdversarialProblemEvox(surrogate_model, image, label, args.epsilon)
                optimizer = MOOattack(args, problem, device)
                results = optimizer.run()

                if results.fit_history.size > 0:
                    fit_history = results.fit_history
                    np.save(adv_exps_dir / "fit_history.npy", fit_history)
                    
                    reference_points = np.array([25, 10])
                    hv_list = []
                    for gen in range(fit_history.shape[0]):
                        fit = fit_history[gen]
                        hv = cal_hypervolume(fit, reference_points)
                        hv_list.append(hv)
                    
                    plt.figure()
                    plt.plot(range(0, len(hv_list)), hv_list, marker="o", linestyle="-")
                    plt.xlabel("Generation")
                    plt.ylabel("Hypervolume")
                    plt.title(f"Hypervolume vs Generation: {image_name}")
                    plt.savefig(adv_exps_dir / "hv.png")
                    plt.close()

                    hv_history = np.array(hv_list)
                    np.save(adv_exps_dir / "hv_history.npy", hv_history)
                    
                pareto_front = results.F
                plt.figure()
                plt.scatter(pareto_front[:, 1], pareto_front[:, 0], c="red", s=70, label="Solutions")
                plt.axvline(x=0, color="gray", linestyle='--', linewidth=2.0, alpha=0.7)
                #plt.xlabel("Adversarial Classification Loss")
                #plt.ylabel("Visual Perceptibility Loss")
                plt.xlabel(r"$f_1$", fontsize=14)
                plt.ylabel(r"$f_2$", fontsize=14)
                #plt.title(f"Pareto Front: {image_name}", fontsize=14)
                plt.savefig(adv_exps_dir / "pareto.pdf", dpi=300, bbox_inches="tight")
                plt.close()

                solutions = results.X  # torch.Tensor
                noises = solutions.view(solutions.shape[0], *image.shape[1:])
                if torch.isnan(noises).any():
                    print(f"\n[Error] Generated image contains NaN!")
                    noises = torch.nan_to_num(noises, nan=0.0, posinf=0.0, neginf=0.0)
                raw_adv_exps = noises + image
                adv_exps = torch.clamp(raw_adv_exps, 0.0, 1.0)
                
                metrics_tensor = cal_similarity(image, adv_exps, lpips_model)
                metrics_file = adv_exps_dir / "metrics.csv"
                with open(metrics_file, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["adv_exp_idx", "linf", "l2", "ssim", "psnr", "lpips", "ms_ssim"])
                    for idx in range(adv_exps.shape[0]):
                        row = [idx] + [metrics_tensor[idx, j].item() for j in range(6)]
                        writer.writerow(row)
                
                adv_exps = (adv_exps.permute((0, 2, 3, 1)).cpu().numpy() * 255).astype(np.uint8)
                for j, adv_exp in enumerate(adv_exps):
                    Image.fromarray(adv_exp).save(adv_exps_dir / f"solution_{j}.png")
                
                done_file = adv_exps_dir / "done.txt"
                with done_file.open("w") as f:
                    f.write(f"runtime: {results.runtime}\ndone\n")
                
                pbar.update(len(file_name))
                
                del optimizer, problem, results
                gc.collect()
                torch.cuda.empty_cache()
        
            else:
                
                noises = attacker(image, label)
                adv_exps = torch.clamp(image + noises, 0.0, 1.0)
                
                metrics_tensor = cal_similarity(image, adv_exps, lpips_model)
                  
                adv_exps = (adv_exps.detach().permute((0, 2, 3, 1)).cpu().numpy() * 255).astype(np.uint8)
                
                num_done = 0
                for i, adv_exp in enumerate(adv_exps):
                    adv_exps_dir = output_dir / Path(file_name[i]).stem
                    adv_exps_dir.mkdir(parents=True, exist_ok=True)
                    
                    if (adv_exps_dir / "done.txt").exists(): 
                        num_done = num_done + 1
                        pbar.update(1)
                        continue
                    
                    Image.fromarray(adv_exp).save(adv_exps_dir / f"solution.png")
                    
                    metrics_file = adv_exps_dir / "metrics.csv"
                    with open(metrics_file, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["adv_exp_idx", "linf", "l2", "ssim", "psnr", "lpips", "ms_ssim"])
                        row = [0] + [metrics_tensor[i, j].item() for j in range(6)]
                        writer.writerow(row)
                    
                    done_file = adv_exps_dir / "done.txt"
                    with done_file.open("w") as f:
                        f.write("done\n")
                    
                pbar.update(len(file_name) - num_done)
            
        del lpips_model
        gc.collect()
        torch.cuda.empty_cache()
    
    else:

        print(f"Evaluating on CNN models: {test_models_cnn}")
        print(f"Evaluating on MLP models: {test_models_mlp}")
        print(f"Evaluating on VIT models: {test_models_vit}")

        all_test_models = test_models_cnn + test_models_mlp + test_models_vit
        
        eval_results = "|"

        for test_model_name, test_model in load_multiple_models(models_name=all_test_models, pretrained_models_dir=Path(args.pretrained_models_dir),
                                                                dataset_name=args.dataset, dataset_to_num_classes=dataset_to_num_classes):

            test_model = test_model.eval().to(device)  # to GPU
            
            for p in test_model.parameters():
                p.requires_grad = False
            
            total_attack = 0
            success_attack = 0
            
            num_attack = 0
            pbar = tqdm.tqdm(desc=f"Eval {test_model_name}", total=attack_limit, ncols=150, file=sys.stdout)
            
            for _, labels, file_names in dataloader:

                # label : torch.Tensor (batch_size,)
                # file_name : tuple[str] (batch_size,)
            
                if num_attack >= attack_limit: break
                
                num_remaining = attack_limit - num_attack
                
                if len(file_names) > num_remaining:
                    label = labels[:num_remaining]
                    file_name = file_names[:num_remaining]
                    num_attack = num_attack + num_remaining
                else:
                    label = labels
                    file_name = file_names
                    num_attack = num_attack + len(file_name)

                if moo_attack_flag == 1:
                    image_name = Path(file_names[0]).stem
                    adv_exps_dir = output_dir / image_name
                    label = labels.item()
                    
                    if not adv_exps_dir.exists(): continue
                    
                    adv_exps_files = list(adv_exps_dir.glob("solution_*.png"))
                    
                    if len(adv_exps_files) == 0: continue
                    
                    total_attack = total_attack + 1
                    
                    adv_exps = []
                    
                    for adv_exp_file in adv_exps_files:
                        try:
                            adv_exp_pil = Image.open(adv_exp_file).convert("RGB")
                            adv_exp = transforms.ToTensor()(adv_exp_pil)
                            adv_exps.append(adv_exp)
                        except Exception:
                            pass
                    
                    if not adv_exps: continue

                    adv_exps = torch.stack(adv_exps, dim=0).to(device)  # to GPU

                    with torch.no_grad():
                        outputs = test_model(adv_exps)
                        preds_classes = outputs.argmax(dim=1)
                    
                    num_success_attack = (preds_classes != label).sum().item()
                    if num_success_attack > 0: success_attack = success_attack + 1 
                    
                    result_on_models_file = adv_exps_dir / "result_on_models.txt"
                    new_line = f"number of successful adversarial examples on {test_model_name}: {num_success_attack}\n"

                    if result_on_models_file.exists():
                        with result_on_models_file.open("r") as f:
                            lines = f.readlines()
                    else:
                        lines = []

                    updated = False
                    for num_line, line in enumerate(lines):
                        if line.startswith(f"number of successful adversarial examples on {test_model_name}:"):
                            lines[num_line] = new_line
                            updated = True
                            break

                    if not updated: lines.append(new_line)

                    with result_on_models_file.open("w") as f:
                        f.writelines(lines)
                    
                    pbar.update(len(file_name))
                    
                else:
                    
                    adv_exps = []
                    valid_labels = []
                    
                    for label, fn in zip(label, file_name):
                        adv_exps_dir = output_dir / Path(fn).stem
                        
                        if not adv_exps_dir.exists(): continue
                        
                        adv_exps_files = list(adv_exps_dir.glob("solution*.png"))
                        
                        if len(adv_exps_files) == 0: continue
                        
                        total_attack = total_attack + 1
                        
                        for adv_exp_file in adv_exps_files:
                            try:
                                adv_exp_pil = Image.open(adv_exp_file).convert("RGB")
                                adv_exp = transforms.ToTensor()(adv_exp_pil)
                                adv_exps.append(adv_exp)
                                valid_labels.append(label)
                            except Exception:
                                pass

                    if not adv_exps: continue

                    adv_exps = torch.stack(adv_exps, dim=0).to(device)
                    labels = torch.stack(valid_labels, dim=0).to(device)
                    
                    with torch.no_grad():
                        outputs = test_model(adv_exps)
                        preds_classes = outputs.argmax(dim=1)
                    success_attack = success_attack + (labels != preds_classes).sum().item()

                    pbar.update(len(file_name))
            
            pbar.close()
                    
            asr = (success_attack / total_attack) * 100 if total_attack > 0 else 0.0
            eval_results = eval_results + f" {asr:.2f} |"
            print(f"\n{test_model_name:20s}: ASR = {asr:.2f}% ({success_attack} / {total_attack} images)")

        print(f"\n{eval_results}")
        
        log_file = Path(args.output_dir) / "results_eval.txt"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        with log_file.open("a") as f:
            f.write(str(output_dir) + "\n" + eval_results + "\n")


if __name__ == "__main__":
    main()
