import argparse
import os
from os.path import join
import pandas as pd

from qformer_video_train import MODULE_FOLDERS, build_eval_loader, load_trainable, test_model
from models.combined_model import AIVidAssessor


def get_args():
    parser = argparse.ArgumentParser('Evaluate one DescQ-Adapter module')

    parser.add_argument('--model_loc', required=True, type=str, help='Trained checkpoint (.pth)')
    parser.add_argument('--datasets', required=True, nargs='+', type=str, help='Datasets to test on (folders in ./dataset/files/)')
    parser.add_argument('--additional_features', nargs='+', default=['qwen3vl_description'], choices=list(MODULE_FOLDERS),
                        help='Must match the module used for training')
    parser.add_argument('--output_dir', default='', type=str,
                        help='Output folder; {dataset} is replaced by the dataset name (default: folder of --model_loc)')
    parser.add_argument('--batch_size', default=16, type=int, help='Batch size for evaluation')
    parser.add_argument('--device', default='cuda', type=str, help='Device to be used for evaluation (cuda/cpu)')
    parser.add_argument('--num_frames', default=80, type=int, help='Number of video frames used during feature extraction')
    parser.add_argument('--memory_bank_length', default=20, type=int, help='Memory bank length used during feature extraction')

    return parser.parse_args()


def main(args):
    model = AIVidAssessor(
        args.device,
        additional_features=args.additional_features,
        is_eval=True,
        num_frames=args.num_frames,
        memory_bank_length=args.memory_bank_length,
    )
    print(f"Loading model from {args.model_loc}...")
    load_trainable(model, args.model_loc, args.device)
    model = model.to(args.device)
    model.eval()

    if len(args.datasets) > 1 and args.output_dir and '{dataset}' not in args.output_dir:
        raise ValueError("--output_dir must contain {dataset} when several datasets are given")

    for dataset in args.datasets:
        print(f"\nEvaluating on {dataset}...\n")
        df_test = pd.read_csv(f'./dataset/files/{dataset}/test.csv')
        loader, pair_df = build_eval_loader(df_test, args, dataset)
        score, df_pred = test_model(model, loader, args, device=args.device, pair_df=pair_df)

        if args.output_dir:
            out_dir, name = args.output_dir.format(dataset=dataset), 'test_results.csv'
        else:
            out_dir, name = os.path.dirname(args.model_loc), f'test_results_{dataset}.csv'
        os.makedirs(out_dir, exist_ok=True)
        df_pred.to_csv(join(out_dir, name), index=False)
        if score is not None:
            print(f"{dataset} {'pairwise accuracy' if pair_df is not None else 'SROCC'}: {score:.4f}")


if __name__=='__main__':
    args = get_args()
    main(args)
