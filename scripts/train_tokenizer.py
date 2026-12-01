import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

def main(
    dataset_paths: list[str],
    model_dir: str,
    vocab_size: int
    ) -> None:
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))

    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.decoder = ByteLevelDecoder()

    special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<EOT>"]
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        min_frequency=2,
        special_tokens=special_tokens,
    )

    tokenizer.train(
        files=dataset_paths, 
        trainer=trainer
        )

    # Make sure model directory exists!
    os.makedirs(model_dir, exist_ok=True)

    tokenizer.save(
        path=os.path.join(model_dir, "tokenizer.json")
    )


if __name__ == '__main__':
    main(
        dataset_paths=[
            "datasets/switchboard.txt"
        ],
        model_dir="outputs/dialogue-rwkv7",
        vocab_size=16_000
    )