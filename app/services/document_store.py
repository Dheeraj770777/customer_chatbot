from dataclasses import dataclass
from pathlib import Path


@dataclass
class DocumentStore:
    data_path: Path
    chunk_size: int
    chunk_overlap: int

    def load_text(self) -> str:
        if not self.data_path.exists():
            return ""
        return self.data_path.read_text(encoding="utf-8").strip()

    def load_chunks(self) -> list[str]:
        text = self.load_text()
        if not text:
            return []

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return []

        header = lines[0]
        rows = lines[1:] if len(lines) > 1 else []
        if not rows:
            return [header]

        chunks: list[str] = []
        current_rows: list[str] = []
        current_size = len(header) + 1

        # Keep full records intact so retrieval remains meaningful for tabular data.
        for row in rows:
            row_len = len(row) + 1
            if current_rows and (current_size + row_len > self.chunk_size):
                chunks.append(header + "\n" + "\n".join(current_rows))

                overlap_chars = max(0, self.chunk_overlap)
                overlap_rows: list[str] = []
                overlap_size = 0
                for existing in reversed(current_rows):
                    candidate = len(existing) + 1
                    if overlap_size + candidate > overlap_chars:
                        break
                    overlap_rows.insert(0, existing)
                    overlap_size += candidate

                current_rows = overlap_rows
                current_size = len(header) + 1 + overlap_size

            current_rows.append(row)
            current_size += row_len

        if current_rows:
            chunks.append(header + "\n" + "\n".join(current_rows))

        return chunks
