#!/usr/bin/env python3
"""
Convert JSON files to structured Markdown format for better RAG processing
"""
import json
import os
from pathlib import Path
from typing import Any, Dict, List


def json_to_markdown(data: Any, indent: int = 0) -> str:
    """Recursively convert JSON data to Markdown format"""
    lines = []
    indent_str = "  " * indent
    
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{indent_str}## {key.replace('_', ' ').title()}")
                lines.append(json_to_markdown(value, indent + 1))
            else:
                lines.append(f"{indent_str}- **{key.replace('_', ' ').title()}**: {value}")
    elif isinstance(data, list):
        for i, item in enumerate(data):
            if isinstance(item, (dict, list)):
                lines.append(f"{indent_str}### Item {i + 1}")
                lines.append(json_to_markdown(item, indent + 1))
            else:
                lines.append(f"{indent_str}- {item}")
    else:
        lines.append(f"{indent_str}{data}")
    
    return "\n".join(filter(None, lines))


def convert_json_file(json_path: Path) -> str:
    """Convert a single JSON file to Markdown"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Create a title from filename
    title = json_path.stem.replace('_', ' ').title()
    
    # Convert to Markdown
    markdown = f"# {title}\n\n"
    markdown += json_to_markdown(data)
    
    return markdown


def main():
    """Convert all JSON files in data/ to Markdown"""
    data_dir = Path("data")
    output_dir = Path("data")
    
    if not data_dir.exists():
        print(f"Error: {data_dir} directory not found")
        return
    
    # Find all JSON files
    json_files = list(data_dir.glob("*.json"))
    
    if not json_files:
        print("No JSON files found in data/ directory")
        return
    
    print(f"Found {len(json_files)} JSON files to convert...")
    
    for json_file in json_files:
        print(f"Converting {json_file.name}...")
        
        try:
            markdown_content = convert_json_file(json_file)
            
            # Write Markdown file
            md_file = output_dir / f"{json_file.stem}.md"
            with open(md_file, 'w', encoding='utf-8') as f:
                f.write(markdown_content)
            
            print(f"  ✓ Created {md_file.name}")
        except Exception as e:
            print(f"  ✗ Error converting {json_file.name}: {e}")
    
    print("\nConversion complete!")


if __name__ == "__main__":
    main()

