"""Generate a small synthetic text file for offline pipeline tests."""
from pathlib import Path

out = Path("data/sample.txt")
out.parent.mkdir(parents=True, exist_ok=True)

parts = []
for i in range(3000):
    words = [f"token{(i * 37 + j * 11) % 5000}" for j in range(80)]
    parts.append(f"Document {i}. " + " ".join(words) + ".")
out.write_text("\n\n".join(parts), encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
