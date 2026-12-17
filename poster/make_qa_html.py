from pathlib import Path
import markdown

base = Path(__file__).resolve().parent
md = (base / "QA_ZH.md").read_text(encoding="utf-8")
body = markdown.markdown(md, extensions=["extra", "tables", "sane_lists"])

css = """
@page { size: A4; margin: 0.65in 0.7in; }
body { font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif; font-size: 10.5pt; line-height: 1.5; color: #111827; }
h1 { font-size: 18pt; color: #1e3a8a; margin: 0 0 8px 0; }
h2 { font-size: 13pt; color: #5b2a86; border-bottom: 1.5px solid #e9d5ff; padding-bottom: 2px; margin: 14px 0 6px 0; }
h3 { font-size: 11pt; color: #111827; margin: 10px 0 3px 0; }
p { margin: 4px 0; }
blockquote { margin: 4px 0 8px 0; padding: 6px 10px; background: #f5f3ff; border-left: 4px solid #5b2a86; }
ul, ol { margin: 4px 0 4px 18px; padding: 0; }
li { margin: 2px 0; }
table { width: 100%; border-collapse: collapse; font-size: 9pt; margin: 6px 0; }
th, td { border: 1px solid #d1d5db; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #f3e8ff; }
code { background: #f3f4f6; padding: 0 2px; }
"""

html = (
    '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
    "<title>答辩问答（中文）</title><style>"
    + css
    + "</style></head><body>"
    + body
    + "</body></html>"
)
(base / "qa_zh.html").write_text(html, encoding="utf-8")
print("wrote qa_zh.html", len(html))
