from tqdm import tqdm
from datasets import load_dataset
from typing import Generator

def load_switchboard(
        repo_id: str = "llm-slice/babylm-switchboard-preprocessed",
        splits: list[str] = ['train', 'validation', 'test'],
        turns_per_line: int = 5
        ) -> Generator[str, None, None]:

    for split in splits:
        print(f"Extracting transcripts from {split} set...")
        ds = load_dataset(repo_id, split=split)

        dialogue: list[str] = []
        prev_speaker: str | None = None

        for row in tqdm(ds):
            speaker, utt = row['text'].strip().split(':\t') # type:ignore
            utt = utt.strip().lower()

            if speaker != prev_speaker:
                prev_speaker = speaker
                dialogue.append(utt)
            else:
                dialogue[-1] = f"{dialogue[-1]} {utt}"

            if len(dialogue) == (turns_per_line + 1):
                yield "<BOD>" + ("<EOT>".join(dialogue[:-1])) + "<EOT>" # Skip final partial turn!

                # Continue with last inserted turn
                dialogue = dialogue[-1:]
            

if __name__ == '__main__':
    with open("datasets/switchboard.txt", mode="w", encoding="utf-8") as file:
        for line in load_switchboard():
            file.write(line + "\n")
    