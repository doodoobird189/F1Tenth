#!/usr/bin/env python3
"""Script to remove emojis from Python files"""

import re
import os
from pathlib import Path

# Common emojis used in the codebase
EMOJI_REPLACEMENTS = {
    '': '[SEED]',
    '': '[CONFIG]',
    '': '[OK]',
    '': '[WARNING]',
    '': '[ERROR]',
    '': '[RACE]',
    '': '[EXPERIMENT]',
    '': '[ENHANCED]',
    '': '[FLAG]',
    '': '[STATS]',
    '': '[UNLOCKED]',
    '': '[NEW]',
    '': '[LOCKED]',
    '': '[TRAINING]',
    '': '[IMPROVING]',
    '': '[TARGET]',
    '': '[START]',
    '': '[1ST]',
    '': '[2ND]',
    '': '[3RD]',
    '': '[4TH]',
    '': '[5TH]',
    '': '[SEARCH]',
    '': '[MAP]',
    '': '[IMAGE]',
    '': '[BUILD]',
}

def remove_emojis_from_file(filepath):
    """Remove emojis from a Python file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Replace known emojis
        for emoji, replacement in EMOJI_REPLACEMENTS.items():
            if emoji in content:
                # For print/log statements, just remove the emoji
                # Keep the space that comes after if present
                content = content.replace(emoji + ' ', '')
                content = content.replace(emoji, '')
        
        # Remove any remaining emojis using regex (Unicode emoji ranges)
        # This catches any emojis we might have missed
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
            "\U0001FA00-\U0001FA6F"  # Chess Symbols
            "\U00002600-\U000026FF"  # Miscellaneous Symbols
            "]+",
            flags=re.UNICODE
        )
        content = emoji_pattern.sub('', content)
        
        # Write back if changed
        if content != original_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return True
        return False
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return False

def main():
    """Main function to process all Python files"""
    base_dir = Path('/home/ethan/F1Tenth/full_rl')
    
    # Directories to skip
    skip_dirs = {'__pycache__', 'build', 'install', '.git', 'venv', 'env'}
    
    files_changed = 0
    files_processed = 0
    
    # Find all Python files in the entire directory tree
    for py_file in base_dir.rglob('*.py'):
        # Skip if in excluded directory
        if any(skip_dir in py_file.parts for skip_dir in skip_dirs):
            continue
        
        files_processed += 1
        if remove_emojis_from_file(py_file):
            files_changed += 1
            print(f"Updated: {py_file.relative_to(base_dir)}")
    
    print(f"\nProcessed {files_processed} files, updated {files_changed} files")

if __name__ == '__main__':
    main()
