#!/bin/bash

# Comprehensive emoji removal from all markdown files
echo "Performing comprehensive emoji cleanup..."

# Find all markdown files and remove ALL emojis
find /home/ethan/F1Tenth -name "*.md" -type f | while read -r file; do
    echo "Cleaning $file..."
    
    # Create backup
    cp "$file" "$file.emoji_backup"
    
    # Remove all Unicode emojis using comprehensive pattern
    sed -i -E 's/[🎯📊🏁⏱️✅🚀📈⚡🧪🔧📁🏆🥇🥈🥉📋📉🔍💡🎨🔥✨💻🛠️🏎️🎊🎉🏃‍♂️🏃‍♀️⚠️🛡️🌪️☁️🛣️📋🏗️⚙️]//g' "$file"
    
    # Remove any remaining common emojis
    sed -i -E 's/[😀😁😂🤣😃😄😅😆😉😊😋😎😍😘🥰😗😙😚☺️🙂🤗🤩🤔🤨😐😑😶🙄😏😣😥😮🤐😯😪😫🥱😴😌😛😜😝🤤😒😓😔😕🙃🤑😲☹️🙁😖😞😟😤😢😭😦😧😨😩🤯😬😰😱🥵🥶😳🤪😵🤢🤮🤧😷🤒🤕🤲👏🙌👍👎👊✊🤛🤜🤞✌️🤟🤘👌🤌🤏👈👉👆👇☝️✋🤚🖐️🖖👋🤙💪🦵🦶👂🦻👃🧠🫀🫁🦷🦴👀👁️👅👄👶🧒👦👧🧑👱👨🧔👩🧓👴👵🙍🙎🙅🙆💁🙋🧏🙇🤦🤷👮🕵️💂🥷👷🤴👸👳👲🧕🤵👰🤰🤱👼🎅🤶🦸🦹🧙🧚🧛🧜🧝🧞🧟💆💇🚶🧍🧎🏃💃🕺🕴️👯🧖🧘🛀🛌👭👫👬💏💑👪👨‍👩‍👧👨‍👩‍👧‍👦👨‍👩‍👦‍👦👨‍👩‍👧‍👧👨‍👨‍👦👨‍👨‍👧👨‍👨‍👧‍👦👨‍👨‍👦‍👦👨‍👨‍👧‍👧👩‍👩‍👦👩‍👩‍👧👩‍👩‍👧‍👦👩‍👩‍👦‍👦👩‍👩‍👧‍👧👨‍👦👨‍👦‍👦👨‍👧👨‍👧‍👦👨‍👧‍👧👩‍👦👩‍👦‍👦👩‍👧👩‍👧‍👦👩‍👧‍👧🗣️👤👥🫂👣🦰🦱🦳🦲]//g' "$file"
    
    # Also remove specific patterns we found
    sed -i -E 's/🏃‍♂️/Quick/g' "$file"
    sed -i -E 's/⚠️/Warning:/g' "$file"
    sed -i -E 's/🛡️/Robustness/g' "$file"
    sed -i -E 's/🌪️/Sensor Noise/g' "$file"
    sed -i -E 's/☁️/Cloud/g' "$file"
    sed -i -E 's/🛣️//g' "$file"
    sed -i -E 's/🏗️/Directory/g' "$file"
    sed -i -E 's/⚙️/Configuration/g' "$file"
    
done

echo "Comprehensive emoji cleanup completed!"
