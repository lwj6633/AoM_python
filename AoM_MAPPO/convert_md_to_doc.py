
import re

def md_to_html(md_text):
    html = "<html><body>"
    lines = md_text.split('\n')
    in_list = False
    
    for line in lines:
        line = line.strip()
        if not line:
            if in_list:
                html += "</ul>"
                in_list = False
            continue
        
        if line.startswith("# "):
            html += f"<h1>{line[2:]}</h1>"
        elif line.startswith("## "):
            html += f"<h2>{line[3:]}</h2>"
        elif line.startswith("### "):
            html += f"<h3>{line[4:]}</h3>"
        elif line.startswith("* "):
            if not in_list:
                html += "<ul>"
                in_list = True
            html += f"<li>{line[2:]}</li>"
        else:
            if in_list:
                html += "</ul>"
                in_list = False
            html += f"<p>{line}</p>"
            
    if in_list:
        html += "</ul>"
    
    html += "</body></html>"
    return html

with open('AoM_MAPPO_Content.md', 'r', encoding='utf-8') as f:
    md_content = f.read()

html_content = md_to_html(md_content)

with open('AoM_MAPPO_Content.doc', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("Conversion complete.")
