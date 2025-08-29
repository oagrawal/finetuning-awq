import argparse
import torch
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.evaluation import evaluate, get_calib_feat
from src.quantization import (
    pseudo_quantize_model_weight,
    pseudo_quantize_model_salient_weight_fp16,
    pseudo_quantize_model_random_weight_fp16,
    pseudo_quantize_model_weight_scaleup
)
from src.utils import get_model_size, MiB

def run_evaluation(model, tokenizer, data_width, group_size):
    model_perplexity = evaluate(model, tokenizer)
    model_size = get_model_size(model, data_width=data_width, group_size=group_size)
    print(f"\nModel perplexity: {model_perplexity:.2f}")
    print(f"Model size: {model_size/MiB:.2f} MiB")

def main():
    parser = argparse.ArgumentParser(description="AWQ Quantization Experiments")
    parser.add_argument('--model_path', type=str, default="facebook/opt-1.3b", help='Hugging Face model path')
    parser.add_argument('--quant_method', type=str, choices=['fp32', 'basic', 'salient_fp16', 'random_fp16', 'scaleup', 'scaleup_ablation'], required=True, help='Quantization method to evaluate')
    parser.add_argument('--w_bit', type=int, default=3, help='Weight bit-width for quantization')
    parser.add_argument('--q_group_size', type=int, default=128, help='Quantization group size')
    parser.add_argument('--scale_factor', type=float, default=2.0, help='Scale factor for the scaleup method')
    args = parser.parse_args()

    if args.quant_method == 'fp32':
        print("--- Evaluating FP32 model ---")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")
        run_evaluation(model, tokenizer, data_width=32, group_size=args.q_group_size)
        return

    if args.quant_method == 'scaleup_ablation':
        print("--- Running Scaleup Ablation Study ---")
        for sf in [1, 2, 3, 4]:
            print(f"\n--- Testing scale factor: {sf} ---")
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")
            input_feat = get_calib_feat(model, tokenizer)
            pseudo_quantize_model_weight_scaleup(model, w_bit=args.w_bit, q_group_size=args.q_group_size, input_feat=input_feat, scale_factor=sf)
            print(f"Scale factor: {sf}")
            run_evaluation(model, tokenizer, data_width=args.w_bit, group_size=args.q_group_size)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        return

    # For other quantization methods
    print(f"--- Evaluating {args.quant_method} quantization ---")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")

    if args.quant_method == 'basic':
        pseudo_quantize_model_weight(model, w_bit=args.w_bit, q_group_size=args.q_group_size)
    else:
        # Methods that require calibration features
        input_feat = get_calib_feat(model, tokenizer)
        if args.quant_method == 'salient_fp16':
            pseudo_quantize_model_salient_weight_fp16(model, w_bit=args.w_bit, q_group_size=args.q_group_size, input_feat=input_feat)
        elif args.quant_method == 'random_fp16':
            pseudo_quantize_model_random_weight_fp16(model, w_bit=args.w_bit, q_group_size=args.q_group_size, input_feat=input_feat)
        elif args.quant_method == 'scaleup':
            pseudo_quantize_model_weight_scaleup(model, w_bit=args.w_bit, q_group_size=args.q_group_size, input_feat=input_feat, scale_factor=args.scale_factor)

    run_evaluation(model, tokenizer, data_width=args.w_bit, group_size=args.q_group_size)

if __name__ == '__main__':
    main()
