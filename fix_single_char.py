#!/usr/bin/env python3
"""
Script to help fix clippy::single_char_binding_names errors by renaming
common single-character variable names to descriptive ones.
"""
import re
import sys

# Common single-char variable patterns and their replacements
REPLACEMENTS = {
    # Function parameters
    r'\b(i|j|k)\b': 'idx',
    r'\b(x|y)\b': 'coord',
    r'\b(w|h)\b': 'width',
    r'\b(n|m)\b': 'count',
    r'\b(r)\b': 'radius',
    r'\b(c)\b': 'color',
    r'\b(p)\b': 'point',
    r'\b(a|b|d)\b': 'val',
    r'\b(t)\b': 'time_val',
    r'\b(s)\b': 'str_val',
    r'\b(u|v)\b': 'vec',
    r'\b(l)\b': 'label',
    r'\b(o)\b': 'other',
    r'\b(q)\b': 'query',
    r'\b(z)\b': 'zoom',
    
    # Loop variables
    r'\bfor (\w+) in\b': r'for \1_idx in',
}

# Context-aware replacements for specific patterns
CONTEXT_PATTERNS = [
    # (pattern, replacement)
    (r'\blet n = (\w+)\.len\(\);\b', r'let count = \1.len();'),
    (r'\blet m = (\w+)\.len\(\);\b', r'let count = \1.len();'),
    (r'\bfor i in 0\.\.n\b', r'for idx in 0..count'),
    (r'\bfor i in 0\.\.m\b', r'for idx in 0..count'),
    (r'\bfor j in 0\.\.n\b', r'for j_idx in 0..count'),
    (r'\bfor k in 0\.\.n\b', r'for k_idx in 0..count'),
    (r'\bfor i in 0\.\.(\w+)\b', r'for idx in 0..\1'),
    (r'\bfor j in 0\.\.(\w+)\b', r'for j_idx in 0..\1'),
    (r'\bfor k in 0\.\.(\w+)\b', r'for k_idx in 0..\1'),
    (r'\bfor (\w+) in 0\.\.(\w+)\b', r'for \1_idx in 0..\2'),
    (r'\blet (x|y) = (\w+) % (\w+);\b', r'let \1_coord = \2 % \3;'),
    (r'\blet (x|y) = (\w+) / (\w+);\b', r'let \1_coord = \2 / \3;'),
    (r'\blet (x|y) = (\w+)\.saturating_sub\((\w+)\);\b', r'let \1_coord = \2.saturating_sub(\3);'),
    (r'\blet (x|y) = \(.*\)\.min\((\w+)\);\b', r'let \1_coord = \2.min(\3);'),
]

def fix_file(content):
    """Apply fixes to file content."""
    # Apply context-aware patterns
    for pattern, replacement in CONTEXT_PATTERNS:
        content = re.sub(pattern, replacement, content)
    
    return content

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 fix_single_char.py <file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    with open(file_path, 'r') as f:
        content = f.read()
    
    fixed = fix_file(content)
    
    with open(file_path, 'w') as f:
        f.write(fixed)
    
    print(f"Fixed {file_path}")