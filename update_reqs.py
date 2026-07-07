with open('requirements.txt', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if line.startswith('numpy'):
        new_lines.append('numpy<2.0.0\n')
    elif line.startswith('opencv-python'):
        new_lines.append('opencv-python==4.9.0.80\n')
    elif line.startswith('pillow'):
        new_lines.append('pillow<11\n')
    elif line.startswith('streamlit'):
        new_lines.append('streamlit==1.32.0\n')
    elif line.startswith('torch=='):
        new_lines.append('torch==2.2.1\n')
    elif line.startswith('torchvision=='):
        new_lines.append('torchvision==0.17.1\n')
    elif line.startswith('ultralytics'):
        if line.startswith('ultralytics-thop'):
            new_lines.append(line)
        else:
            new_lines.append('ultralytics>=8.3.0\n')
    else:
        new_lines.append(line)

with open('requirements.txt', 'w') as f:
    f.writelines(new_lines)
