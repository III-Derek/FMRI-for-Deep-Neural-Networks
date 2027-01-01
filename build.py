"""Build a portable HTML file using the Python standard library."""
from pathlib import Path

root = Path(__file__).parent
def read(file):
    return (root/file).read_text(encoding="utf8")

code = read("engine.js") + "\nconst examples=" + read("models.json").replace("<","\\u003c") + ";\n" + read("viewer.js")
(root/"index.html").write_text(read("viewer.html").replace("<!--SCRIPTS-->", "<script>\n"+code+"\n</script>"), encoding="utf8")
