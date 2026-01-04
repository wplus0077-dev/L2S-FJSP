import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from parameters import get_parser
from src.utils.data_loader import generate_and_save_dataset


def main():
    """Main data generation function"""
    parser = get_parser()

    # Add data generation specific arguments
    parser.add_argument('--n_instances', type=int, default=100,
                       help='Number of instances to generate')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for generated instances')
    parser.add_argument('--seed', type=int, default=123,
                       help='Random seed for data generation')

    args = parser.parse_args()

    print("=" * 60)
    print("FJSP Instance Generation")
    print("=" * 60)
    print(f"Dataset type: {args.dataset}")
    print(f"Problem size: {args.n_jobs}x{args.n_machines}")
    print(f"Processing time range: [{args.pt_low}, {args.pt_high}]")
    print(f"Number of instances: {args.n_instances}")
    print(f"Output directory: {args.output_dir}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)

    # Generate and save dataset
    generate_and_save_dataset(
        n_instances=args.n_instances,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        n_machines=args.n_machines,
        pt_low=args.pt_low,
        pt_high=args.pt_high,
        dataset_type=args.dataset,
        data_suffix='mix',  # Can be made configurable
        seed=args.seed
    )

    print("\\nData generation completed!")


if __name__ == '__main__':
    main()
