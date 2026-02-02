import argparse


class Arguments:
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()

        # Dataset
        self.parser.add_argument(
            "--target_data",
            type=str,
            help="target dataset(s), split by +",
            default="cora"
        )

        # Common
        self.parser.add_argument("--seed", type=int, default=666, help="random seed")

        # TTA: trainable parameters
        self.parser.add_argument(
            "--trainable_graph",
            type=str,
            default="mlp",
            choices=["mlp", "pe_norm", "mlp+pe_norm"],
        )

        self.parser.add_argument(
            "--im_lambda",
            type=float,
            default=1.0,
            help="Information maximization diversity weight.",
        )

        # Model / checkpoint
        self.parser.add_argument(
            "--ckpt", type=str, help="the name of checkpoint", default="pretrained_graphclip"
        )

        # Training settings (defaults loaded from dataset YAML config)
        self.parser.add_argument("--lr", type=float, help="learning rate", default=None)
        self.parser.add_argument("--weight_decay", type=float, help="weight decay", default=None)
        self.parser.add_argument("--batch_size", type=int, help="batch size", default=None)

        # Text encoder
        self.parser.add_argument(
            "--lm_type",
            type=str,
            help="text model type",
            default="tiny",
            choices=["tiny", "sbert", "deberta", "bert", "e5"],
        )
        self.parser.add_argument(
            "--hf_cache_dir",
            type=str,
            default="path to LLM",
            help="HuggingFace cache dir for loading the text encoder.",
        )

        # Multi-view settings
        self.parser.add_argument(
            "--num_views",
            type=int,
            default=None,
            help="Number of random-walk views (M) for multi-view generation.",
        )

        # Retrieval settings
        self.parser.add_argument(
            "--k_d",
            type=int,
            default=None,
            help="Top-K fine-grained descriptions selected by percentile similarity.",
        )
        self.parser.add_argument(
            "--k_s",
            type=int,
            default=None,
            help="Top-K neighbors retrieved from memory bank.",
        )
        self.parser.add_argument(
            "--alpha",
            type=float,
            default=None,
            help="Feature smoothing factor: z_refined = alpha*z_node + (1-alpha)*mean(neighbors).",
        )
        self.parser.add_argument(
            "--percentile",
            type=float,
            default=None,
            help="Percentile over M-view similarities for robust scoring.",
        )

        # Memory bank filtering
        self.parser.add_argument(
            "--tau_vote",
            type=float,
            default=None,
            help="Majority voting threshold for memory bank filtering.",
        )
        self.parser.add_argument(
            "--tau_var",
            type=float,
            default=None,
            help="Variance threshold for memory bank filtering.",
        )
        self.parser.add_argument(
            "--tau_ent",
            type=float,
            default=None,
            help="Entropy threshold for memory bank filtering.",
        )

        # TTA mode
        self.parser.add_argument(
            "--tta_train_mode",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Whether to run TTA forward passes in model.train() mode.",
        )

        # Sampling settings
        self.parser.add_argument(
            "--restart", type=float, help="restart ratio of random walk", default=None
        )
        self.parser.add_argument("--walk_steps", type=int, help="random walk steps", default=None)
        self.parser.add_argument("--k", type=int, help="k-hop for khop sampler", default=None)
        self.parser.add_argument(
            "--sampler",
            type=str,
            help="sampler choice",
            default=None,
            choices=["rw", "khop", "shadow"],
        )

    def parse_args(self):
        return self.parser.parse_args()
