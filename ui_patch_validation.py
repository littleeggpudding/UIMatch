import xml.etree.ElementTree as ET
import re, json, io, os, base64
import argparse, logging
from PIL import Image, ImageDraw, ImageFont
from llm_io import *
import ast, time, cv2
from math import sqrt
import numpy as np
from typing import Dict, List, Tuple, Union
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Llama4ForConditionalGeneration
from transformers import BitsAndBytesConfig
from ui_similarity import extract_all_gui_components_from_json, compute_ssim
from ui_similarity import selected_size_gui_components, extract_selected_components_bounds_images, rank_all_componets, ori_ui_extract

def gui_match_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, update_xml_file, updata_image_list):
    analyze_ori_scenarios_prompt = f"""
I will provide you with the original application version's screenshot (marked with red boxes indicating the original UI component), the original UI bounds (the position/bounds of the original UI component in the screenshot), and the original UI path (the path of the original UI component in the xml file).
    
* Original Screenshot
```
please see the figure 1.
```

* Original UI Bounds
```
{ori_gui_position}
```

* Original UI Path
```
{ori_gui_xpath}
```

"""
    
    analyze_update_effects_prompt = f"""
I will provide you with the updated application version's screenshot and the xml.file content, Please analyze the XML file and find the updated UI bounds (the position/bounds of the updated UI components in the screenshot).

* Updated Screenshot
```
please see the figure 2.
```

* Updated XML File
```
{update_xml_file}
```

"""
    
    system_prompt = """
You are an Android developer who is skilled at analyzing component location relationships by combining GUI and XML information.

There is a special task scenario that you need to solve. In the software version iteration, the UI components of the updated version may change compared to the original version. You need to browse the original version of the UI component information, and then analyze the updated version of the UI component information to find the location/bounds of the updated components.

First, you will obtain the original version of the UI component information, including screenshots of the original components, their locations, and XML paths.
Second, you will obtain the updated version of the UI component information, including screenshots of the updated components and XML file details. You will need to analyze the XML files to determine the locations/bounds of the updated components.
Finally, you need return the updated UI component Location (i.e., bounds).

EXAMPLE OUTPUT:

```result.md
### Analyze_Process  
Analyze the UI-related info between original and updated version of the UI component, and explain how to find the location of updated UI component.

### Updated_UI_Bounds
[x,y][z,w]
```

"""

    user_prompt = {}

    user_prompt['ori_analyze'] = ori_image_highlight_list + [
        {"type": "text", "text": analyze_ori_scenarios_prompt}
    ] 

    user_prompt['update_analyze'] = updata_image_list + [
        {"type": "text", "text": analyze_update_effects_prompt}
    ] 

    return system_prompt, user_prompt


def gui_validate_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, pre_gui_position, pre_gui_xpath, pre_image_highlight_list, update_xml_file):
    analyze_ori_scenarios_prompt = f"""
I will provide you with the original application version's screenshot (marked with red boxes indicating the UI component in original version), the original UI bounds (the position/bounds of the original UI component in the screenshot), and the original UI path (the path of the original UI component in the original xml file).
    
* Original Screenshot
```
please see the figure 1.
```

* Original UI Bounds
```
{ori_gui_position}
```

* Original UI Path
```
{ori_gui_xpath}
```

"""
    
    analyze_pre_scenarios_prompt = f"""
I will provide you with the updated application version's screenshot (marked with red boxes indicating the UI component in updated version), the updated UI bounds (the position/bounds of the updated UI component in the screenshot), and the updated UI path (the path of the updated UI component in the updated xml file).
I also provide the xml.file of the updated version.
Please analyze whether the components in the updated version and the original version match. If match, please return "[Match Successful]". Else, please analyze the updated XML file and find the correct updated UI bounds (the position/bounds of the updated UI components in the screenshot).

* Updated Screenshot
```
please see the figure 2.
```

* Updated UI Bounds
```
{pre_gui_position}
```

* Updated UI Path
```
{pre_gui_xpath}
```

* Updated XML File
```
{update_xml_file}
```

"""
    
    
    
    system_prompt = """
You are an Android developer who is skilled at analyzing component location relationships by combining GUI and XML information.

There is a special task scenario that you need to solve: 
In the software version iteration, an UI component of the updated version/platform may change compared to the original version/platform. However, developers may have incorrectly marked the location of components in the new version/platform that correspond to those in the old version/platform.
You need to browse the original version/platform of the UI component screenshot and the updated version/platform of the UI component screenshot. Finally, determine whether the components in the updated version match those in the original version.

First, you will obtain the original version of the UI component information, including screenshots of the original components, their locations, and XML paths.
Second, you will obtain the updated version of the UI component information, including screenshots of the updated components and XML file details. You will need to analyze the XML files to determine the locations/bounds of the updated components.
Finally, You need to analyze whether the components in the updated version and the original version match. 
    1. If the components in the updated version match those in the original version, please return “Match Successful.” 
    2. If the components in the updated version do not match those in the original version, please refer to the details in the updated version's XML file and return the correct component location (i.e., bounds) of the original version's components in the updated version's screenshot.


EXAMPLE OUTPUT:

1. If the components in the updated version match those in the original version:
```result.md
### Analyze_Process  
Analyze the UI-related info between original and updated version of the UI component, and explain whether the components in the screenshot of the updated version match those in the screenshot of the original version.

### Updated_UI_Bounds
[x,y][z,w]
```

2. If the components in the updated version match those in the original version:
```result.md
### Analyze_Process  
Analyze the UI-related info between original and updated version of the UI component, and explain whether the components in the screenshot of the updated version match those in the screenshot of the original version.

### Updated_UI_Bounds
[Match Successful]
```

"""
    user_prompt = {}

    user_prompt['ori_analyze'] = ori_image_highlight_list + [
        {"type": "text", "text": analyze_ori_scenarios_prompt}
    ] 

    user_prompt['update_analyze'] = pre_image_highlight_list + [
        {"type": "text", "text": analyze_pre_scenarios_prompt}
    ] 

    return system_prompt, user_prompt




def ori_pre_prompt_construction(ori_image_highlight_list, pre_image_highlight_list, ori_gui_position, pre_gui_position, ori_gui_xpath, pre_gui_xpath):
    analyze_ori_scenarios_prompt = f"""
I will provide you with the original marked UI component in screenshot (marked with red boxes indicating the UI component).
    
* Original Screenshot
```
please see the figure 1.
```

* Original Marked UI Component Bounds
```
{ori_gui_position}
```
"""
    
    if ori_gui_xpath != '' and pre_gui_xpath != '': 
        analyze_ori_scenarios_prompt = f"""
I will provide you with the original marked UI component in screenshot (marked with red boxes indicating the UI component).
    
* Original Screenshot
```
please see the figure 1.
```

* Original Marked UI Component Bounds
```
{ori_gui_position}
```

* Original Marked UI Component XPath
```
{ori_gui_xpath}
```
"""
        

    analyze_pre_scenarios_prompt = f"""
I will provide you with the updated marked UI component in screenshot (marked with red boxes indicating the UI component).
    
* Updated Screenshot
```
please see the figure 2.
```

* Updated Marked UI Component Bounds
```
{pre_gui_position}
```
"""
    
    if ori_gui_xpath != '' and pre_gui_xpath != '':
        analyze_pre_scenarios_prompt = f"""
I will provide you with the updated marked UI component in screenshot (marked with red boxes indicating the UI component).
    
* Updated Screenshot
```
please see the figure 2.
```

* Updated Marked UI Component Bounds
```
{pre_gui_position}
```

* Updated Marked UI Component XPath
```
{pre_gui_xpath}
```
"""
    
    
    system_prompt = """

There is a special task scenario that you need to solve: 
In the software cross version/platform/device iteration/changed, an similar UI component of the updated version/platform/device may change compared to the original version/platform/device. However, developers may have incorrectly marked the location of components using red boxes in the new version/platform/device that correspond to those in the old version/platform/device.
You need to browse the original version/platform/device of the UI component screenshot and the updated version/platform/device of the UI component screenshot. Then, determine whether the marked components (marked with red boxes) in the updated version/platform/device match those in the original version/platform/device.

Please ignore any differences in style details and visual representations between the two different versions/platforms/devices. Our goal is simply to find and compare specific similar functions or styles or content of marked UI components in the two screenshots.

There are 3 conditions(function or style or content), when the marked UI component's function or style or content of the two versions/platforms/devices are consistent or similar, return [Match Success] if any one condition is met.
There are 3 conditions(function or style or content), when the marked UI component's function and style and content of the two versions/platforms/devices are inconsistent, return [Match Fail] if all conditions are not met.


EXAMPLE OUTPUT:

```result.md
### Analyze_Process  
Analyze the marked UI (marked with red boxes) between original and updated version/platform/device of the UI component, and explain whether the components in the screenshot of the updated version/platform/device match or similar those in the screenshot of the original version/platform/device.

### Analyze_Result
[Match Success] or [Match Fail]
```

"""
    user_prompt = {}

    user_prompt['ori_analyze'] = ori_image_highlight_list + [
        {"type": "text", "text": analyze_ori_scenarios_prompt}
    ] 

    user_prompt['update_analyze'] = pre_image_highlight_list + [
        {"type": "text", "text": analyze_pre_scenarios_prompt}
    ] 

    return system_prompt, user_prompt


def component_match_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, ori_image_component_list, updata_image_list):
    analyze_ori_scenarios_prompt = f"""
I will provide you with the original application version's screenshot (marked with red boxes indicating an original UI component) and the original UI component Figure.


* Original Screenshot
```
please see the Figure 1.
```

* Original UI component Figure
```
please see the UI component figure.
```
"""
    
#     analyze_ori_scenarios_prompt = f"""
# I will provide you with the original application version's screenshot (marked with red boxes indicating an original UI component) and the original UI component Figure.


# * Original Screenshot
# ```
# please see the Figure 1.
# ```

# * Original UI component Figure
# ```
# please see the UI component figure.
# ```

# * Original UI component Bounds
# ```
# {ori_gui_position}
# ```
# """
    
    analyze_update_effects_prompt = f"""
I will provide you with the updated application version's screenshot. Different UI components are marked with green boxes and assigned a numerical sequence number. You need to analyze the screenshots of the Updated version and identify an UI component that is most similar to the original UI component of the Original version, then provide the component sequence numbers.

* Updated Screenshot
```
please see the Figure 2.
```
"""
    
    system_prompt = """
You are an Android developer who is skilled at analyzing component location relationships by combining GUI.

There is a special task scenario that you need to solve. In the software version iteration, an UI component of the updated version may change compared to the original version. You need to browse the original version of the UI component information, and then analyze the updated version of the UI component information to find the best matched UI number in the Updated Screenshot.

First, you will obtain the original version of the UI component information, including screenshots of the original component (marked with red boxes indicating the original UI component).
Second, you will obtain the updated version of the UI component information, including screenshots of the updated component (marked with green boxes indicating all updated UI components). You will need to analyze screenshots of two versions, to determine a best matched UI component's Number in Updated Screenshot.
Finally, you need return the best matched UI component's Number in the Updated Screenshot.

EXAMPLE OUTPUT:

```result.md
### Analyze_Process  
Analyze the UI-related info between original and updated version of the UI component, and explain how to find the matched UI component's Number in Updated Screenshot.

### Matched_UI_No
[18]
```

"""

    user_prompt = {}

    user_prompt['ori_analyze'] = ori_image_highlight_list + ori_image_component_list + [
        {"type": "text", "text": analyze_ori_scenarios_prompt}
    ]

    user_prompt['update_analyze'] = updata_image_list + [
        {"type": "text", "text": analyze_update_effects_prompt}
    ]

    return system_prompt, user_prompt


def page_found_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, ori_image_component_list, updata_image_list):
    analyze_ori_scenarios_prompt = f"""
I will provide you with the original application version's screenshot (marked with red boxes indicating an original UI component) and the original UI component Figure.


* Original Screenshot
```
please see the Figure 1.
```

* Original UI component Figure
```
please see the UI component figure.
```
"""
    
#     analyze_ori_scenarios_prompt = f"""
# I will provide you with the original application version's screenshot (marked with red boxes indicating an original UI component) and the original UI component Figure.


# * Original Screenshot
# ```
# please see the Figure 1.
# ```

# * Original UI component Figure
# ```
# please see the UI component figure.
# ```

# * Original UI component Bounds
# ```
# {ori_gui_position}
# ```
# """
    
    analyze_update_effects_prompt = f"""
I will provide you with the updated application version's screenshot, Please analyze whether the marked components in the old version screenshot can be found in the new version screenshot.

* Updated Screenshot
```
please see the Figure 2.
```
"""
    
    system_prompt = """
You are an Android developer who is skilled at analyzing component location relationships by combining GUI.

There is a special task scenario that you need to solve. In the software version iteration, an UI component of the updated version may change compared to the original version. You need to browse the original version of the UI component information, and then please analyze whether the marked components in the old version screenshot can be found in the new version screenshot.

First, you will obtain the original version of the UI component information, including screenshots of the original component (marked with red boxes indicating the original UI component).
Second, you will obtain the updated version of the UI component information, including screenshots of the updated component. You will need to analyze screenshots of two versions, to determine whether the marked components in the old version screenshot can be found in the new version screenshot.
Finally, you need return your answer. If the marked components in the old version screenshot can be found in the new version screenshot, return YES; else, return NO.

EXAMPLE OUTPUT:

```result.md
### Analyze_Process  
Analyze the UI-related info between original and updated version, and explain whether the marked components in the old version screenshot can be found in the new version screenshot..

### Your Answer
YES or NO
```

"""

    user_prompt = {}

    user_prompt['ori_analyze'] = ori_image_highlight_list + ori_image_component_list + [
        {"type": "text", "text": analyze_ori_scenarios_prompt}
    ]

    user_prompt['update_analyze'] = updata_image_list + [
        {"type": "text", "text": analyze_update_effects_prompt}
    ]

    return system_prompt, user_prompt


def get_find_result(analyze_result: str) -> str:
    find_result = ''

    try:
        # 匹配 Your Answer 段落后面的 YES 或 NO（支持换行和 Markdown 格式）
        m = re.search(
            r'(?is)^\s*(?:#+\s*)?Your\s+Answer\b[\s:：]*([\s\S]*?)\b(YES|NO)\b',
            analyze_result,
            re.M
        )
        if m:
            # 捕获到的结果
            answer_block = m.group(1) + m.group(2)
            # 优先 YES
            if re.search(r'\bYES\b', answer_block, re.I):
                find_result = 'YES'
            elif re.search(r'\bNO\b', answer_block, re.I):
                find_result = 'NO'
    except Exception:
        find_result = ''

    return find_result


MAX_IMAGE_SIZE = 4 * 1024 * 1024  # 4MB

def encode_image_claude(image_path):
    # print('Pre-processing Claude Images...')
    def compress_image(image_path, format):
        img = Image.open(image_path)
        buffer = io.BytesIO()
        for quality in range(95, 10, -5):
            buffer.seek(0)
            buffer.truncate()
            img.save(buffer, format=format, quality=quality, optimize=True)
            if buffer.tell() <= MAX_IMAGE_SIZE:
                return buffer.getvalue()
        raise ValueError(f"Error: {image_path}")

    # get the image size
    file_size = os.path.getsize(image_path)
    ext = image_path.split('.')[-1].lower()
    img_format = 'JPEG' if ext in ['jpg', 'jpeg'] else ext.upper()

    if file_size > MAX_IMAGE_SIZE:
        # print(f"preprocessing image: {image_path}")
        compressed_data = compress_image(image_path, img_format)
        return base64.b64encode(compressed_data).decode("utf-8")
    else:
        # print(f"IMAGE_SIZE = {file_size}")
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

# Function to encode the image
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")
    
def get_bug_scenarion_images(image_sets_path, args):
    # print(image_sets_path)
    image_file_list = []
    if os.path.isdir(image_sets_path): # is dir
        image_file_list = os.listdir(image_sets_path)
    else: # not dir, is file path
        image_file_list = [image_sets_path]
    # print(image_file_list)
    
    if image_file_list is not None:
        for index, image_file in enumerate(image_file_list):
            if os.path.isdir(image_sets_path):
                image_path = os.path.join(image_sets_path, image_file) # Path to your image
            else:
                image_path = image_file
            
            image_type = 'png'
            if 'png' in image_path:
                image_type = 'png'
            elif 'jpg' in image_path:
                image_type = 'jpg'
                if 'claude' in args.base_model: image_type = 'jpeg'
            elif 'jpeg' in image_path:
                image_type = 'jpeg'
            elif 'gif' in image_path:
                image_type = 'gif'
            else:
                image_type = image_path.split('.')[-1].strip()
            
            if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'deepseek' in args.base_model or 'qwen' in args.base_model:
                base64_image = encode_image(image_path) # Getting the Base64 string
                image_file_list[index] = {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{image_type};base64,{base64_image}"},
                }
            elif 'Qwen' in args.base_model:
                base64_image = encode_image(image_path) # Getting the Base64 string
                image_file_list[index] = {
                    "type": "image",
                    "image": f"data:image;base64,{base64_image}",
                }
            elif 'claude' in args.base_model:
                base64_image = encode_image_claude(image_path)
                image_file_list[index] = {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": f"image/{image_type}",
                        "data": base64_image,
                    },
                }
            else:
                logger.info('Please give a supported model')
    return image_file_list

def save_markdown(content, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"已保存 Markdown 文件: {filepath}")

def read_markdown(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    return content

def save_json_file(file_path, data):
    """save JSON"""
    with open(file_path, 'w', encoding='utf-8') as json_file:
        json.dump(data, json_file, indent=4)  

def read_txt(file_path):
    with open(file_path, 'r') as f:
        f_content = f.read()
    return f_content

def load_ui_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def parse_bounds(bounds_str):
    match = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds_str)
    if match:
        return tuple(map(int, match.groups()))
    return None

def parse_path_segment(segment):
    """
    解析路径段，例如 "__Common__[6]" -> ("__Common__", 6)
    """
    match = re.match(r"([^\[]+)(\[(\d+)\])?", segment)
    if match:
        type_name = match.group(1)
        index = int(match.group(3)) if match.group(3) else 0
        return type_name, index
    return segment, 0

# def find_element_by_full_path(node, path_str):
#     """
#     按给定路径查找节点，路径类似 /A/B[1]/C
#     """
#     path_segments = [seg for seg in path_str.strip("/").split("/") if seg]
#     current_node = node

#     for segment in path_segments:
#         type_name, index = parse_path_segment(segment)
#         children = current_node.get("children", [])

#         # 找出所有 type 匹配的孩子节点
#         matching_children = [child for child in children
#                              if child.get("attributes", {}).get("type") == type_name]

#         if index >= len(matching_children):
#             return None

#         current_node = matching_children[index]

#     return current_node

def find_element_by_full_path(node, path_str):
    """
    按给定路径查找节点，路径类似 /A/B[1]/C
    增强版：增加根节点 fallback 匹配逻辑
    """

    def _match(node, path_str):
        """内部方法：尝试用指定路径匹配"""
        path_segments = [seg for seg in path_str.strip("/").split("/") if seg]
        current_node = node

        for segment in path_segments:
            type_name, index = parse_path_segment(segment)
            children = current_node.get("children", [])

            matching_children = [
                child for child in children
                if child.get("attributes", {}).get("type") == type_name
            ]

            if index >= len(matching_children):
                return None

            current_node = matching_children[index]

        return current_node

    # 第一次直接匹配
    result = _match(node, path_str)
    if result is not None:
        return result

    # 取出根路径名
    path_segments = [seg for seg in path_str.strip("/").split("/") if seg]
    if not path_segments:
        return None
    root_name = path_segments[0].split("[")[0]  # 去掉可能的 [index]

    # 第二次尝试：根节点替换为 root
    if root_name != "root":
        new_path = path_str.replace(root_name, "root", 1)
        result = _match(node, new_path)
        if result is not None:
            return result

    # 第三次尝试：特殊情况 com.ohos.sceneboard
    if root_name == "com.ohos.sceneboard":
        # 先替换为 WindowScene
        new_path = path_str.replace("com.ohos.sceneboard", "WindowScene", 1)
        result = _match(node, new_path)
        if result is not None:
            return result

        # 再替换为 root
        new_path = path_str.replace("com.ohos.sceneboard", "root", 1)
        result = _match(node, new_path)
        if result is not None:
            return result

    return None


def draw_image(ori_screenshot_path, x1, y1, x2, y2):
    # 打开截图
    image = Image.open(ori_screenshot_path)
    draw = ImageDraw.Draw(image)

    # 画红色矩形框
    try:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=5)
    except:
        pass

    # 保存或显示图像
    image_path = ''

    if '.png' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.png', '_highlight.png'))
        image_path = ori_screenshot_path.replace('.png', '_highlight.png')
    elif '.jpeg' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.jpeg', '_highlight.jpeg'))
        image_path = ori_screenshot_path.replace('.jpeg', '_highlight.jpeg')
    # image.show()

    return image, image_path

def draw_ori_image(ori_screenshot_path, x1, y1, x2, y2):
    # 打开截图
    image = Image.open(ori_screenshot_path).convert("RGBA")
    draw = ImageDraw.Draw(image)

    # 计算组件大小
    w, h = x2 - x1, y2 - y1
    diag = sqrt(w**2 + h**2)

    # 动态边框宽度
    border_width = int(max(2, min(12, diag * 0.02)))

    # 画红色矩形框
    draw.rectangle([x1, y1, x2, y2], outline="red", width=border_width)

    # ===== 添加文字标记 =====
    label = "original UI component"

    # 动态字体大小（随框大小变化）
    font_size = int(max(50, min(32, diag * 0.08)))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()

    # 获取文字大小
    # text_w, text_h = draw.textsize(label, font=font)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # 文字放在矩形框上方，居中对齐
    text_x = x1 + (w - text_w) // 2
    text_y = max(0, y1 - text_h - 6)  # 避免超出图片顶部

    # 背景框（半透明红色）
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    padding = 4
    bg_coords = [
        text_x - padding, text_y - padding,
        text_x + text_w + padding, text_y + text_h + padding
    ]
    overlay_draw.rectangle(bg_coords, fill=(255, 0, 0, 128))  # 半透明红
    image = Image.alpha_composite(image, overlay)

    # 绘制文字（黑色）
    draw = ImageDraw.Draw(image)
    draw.text((text_x, text_y), label, fill="black", font=font)

    # ===== 保存或显示图像 =====
    if ori_screenshot_path.lower().endswith(".png"):
        image_path = ori_screenshot_path.replace(".png", "_highlight.png")
    elif ori_screenshot_path.lower().endswith(".jpeg"):
        image_path = ori_screenshot_path.replace(".jpeg", "_highlight.jpeg")
    else:
        image_path = ori_screenshot_path.replace(".jpg", "_highlight.jpg")

    image.convert("RGB").save(image_path)

    return image, image_path

def get_adaptive_font_size(text, available_width, available_height, max_font_size=100):
    """
    根据可用空间自动计算最佳字体大小
    """
    font_size = max_font_size


    
    while font_size > 8:  # 最小字体限制
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype("Arial.ttf", font_size)  # Windows
            except:
                try:
                    font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)  # macOS
                except:
                    font = ImageFont.load_default()
                    break
        
        # 创建临时画布测试文字尺寸
        temp_img = Image.new('RGB', (1, 1))
        temp_draw = ImageDraw.Draw(temp_img)
        
        # 获取文字边界框
        bbox = temp_draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # 检查文字是否适合可用空间（留15%的边距）
        margin = 0.85
        if (text_width <= available_width * margin and 
            text_height <= available_height * margin):
            return font, font_size
            
        font_size -= 2  # 每次减小2px
    
    # 如果都不合适，返回默认字体
    try:
        font = ImageFont.truetype("arial.ttf", 8)
    except:
        font = ImageFont.load_default()
    
    return font, 8

def draw_ori_image_new(ori_screenshot_path, x1, y1, x2, y2):
    # 打开截图
    image = Image.open(ori_screenshot_path).convert("RGBA")
    draw = ImageDraw.Draw(image)

    # 计算组件大小
    w, h = x2 - x1, y2 - y1
    diag = sqrt(w**2 + h**2)

    # 动态边框宽度
    border_width = int(max(2, min(12, diag * 0.02)))

    # 画红色矩形框
    draw.rectangle([x1, y1, x2, y2], outline="red", width=border_width)

    # ===== 添加文字标记 =====
    label = "original UI component"

    # 自适应字体大小
    # 方法1：基于矩形框大小自适应
    available_width = w  # 可用宽度为矩形框宽度
    available_height = h * 0.3  # 可用高度为矩形框高度的30%
    max_font_size = min(w // 8, h // 3, 80)  # 根据框大小设定最大字体
    
    font, font_size = get_adaptive_font_size(label, available_width, available_height, max_font_size)

    # 获取文字大小
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # 文字放在矩形框上方，居中对齐
    text_x = x1 + (w - text_w) // 2
    text_y = max(0, y1 - text_h - 6)  # 避免超出图片顶部
    
    # 如果上方空间不够，放到矩形框内部顶部
    if text_y < 0:
        text_y = y1 + 6
        text_x = x1 + (w - text_w) // 2

    # 背景框（半透明红色）
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    padding = max(4, font_size // 10)  # 根据字体大小调整内边距
    bg_coords = [
        text_x - padding, text_y - padding,
        text_x + text_w + padding, text_y + text_h + padding
    ]
    overlay_draw.rectangle(bg_coords, fill=(255, 0, 0, 128))  # 半透明红
    image = Image.alpha_composite(image, overlay)

    # 绘制文字（白色，在红色背景上更清晰）
    draw = ImageDraw.Draw(image)
    draw.text((text_x, text_y), label, fill="white", font=font)

    # 添加黑色描边效果（可选，让文字更突出）
    for adj_x in [-1, 0, 1]:
        for adj_y in [-1, 0, 1]:
            if adj_x != 0 or adj_y != 0:
                draw.text((text_x + adj_x, text_y + adj_y), label, fill="black", font=font)
    
    # 再次绘制白色文字在顶层
    draw.text((text_x, text_y), label, fill="white", font=font)

    # ===== 保存或显示图像 =====
    if ori_screenshot_path.lower().endswith(".png"):
        image_path = ori_screenshot_path.replace(".png", "_highlight.png")
    elif ori_screenshot_path.lower().endswith(".jpeg"):
        image_path = ori_screenshot_path.replace(".jpeg", "_highlight.jpeg")
    else:
        image_path = ori_screenshot_path.replace(".jpg", "_highlight.jpg")

    image.convert("RGB").save(image_path)

    return image, image_path

def draw_ori_image_with_caption(ori_screenshot_path, x1, y1, x2, y2, 
                                label="original UI component", caption="Figure 1: Original Screenshot"):
    # 打开截图
    image = Image.open(ori_screenshot_path)
    draw = ImageDraw.Draw(image)

    # 动态调整边框宽度
    w, h = x2 - x1, y2 - y1
    diag = (w**2 + h**2) ** 0.5
    line_width = max(2, int(diag * 0.01))  

    # 画红色矩形框
    draw.rectangle([x1, y1, x2, y2], outline="red", width=line_width)

    # 标签（红框上方）
    font_size = max(5, int(line_width * 5))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        font = ImageFont.load_default()

    try:
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except AttributeError:
        text_w, text_h = draw.textsize(label, font=font)

    text_x = x1
    text_y = max(0, y1 - text_h - 5)
    draw.rectangle([text_x, text_y, text_x + text_w + 6, text_y + text_h + 4], fill="red")
    draw.text((text_x + 3, text_y + 2), label, fill="white", font=font)

    # --- 在底部加白色背景 ---
    caption_height = max(20, image.height // 30)  # 大幅增加高度：原图高度的 1/8，至少 100px
    new_h = image.height + caption_height
    new_image = Image.new("RGB", (image.width, new_h), "white")
    new_image.paste(image, (0, 0))

    draw_new = ImageDraw.Draw(new_image)

    # --- 直接计算最大字体大小 ---
    # 先尝试一个基础的大字体
    base_font_size = int(caption_height * 0.5)  # 使用区域高度的70%作为起始
    
    # 从大字体开始测试，逐步减小直到找到合适的
    font_size = base_font_size
    
    for test_size in range(base_font_size, 20, -5):  # 从大到小测试，步长为5
        try:
            # 尝试使用粗体字体
            test_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", test_size)
        except:
            try:
                test_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", test_size)
            except:
                test_font = ImageFont.load_default()
        
        # 获取文本尺寸
        try:
            bbox = draw_new.textbbox((0, 0), caption, font=test_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except AttributeError:
            text_width, text_height = draw_new.textsize(caption, font=test_font)
        
        # 检查是否适合（留少量边距）
        if text_width <= image.width - 20 and text_height <= caption_height - 10:
            font_size = test_size
            break
    
    # 确保字体不会太小
    font_size = max(5, font_size)  # 最小50px
    # 创建最终字体对象
    try:
        # 优先使用粗体字体
        cap_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            cap_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            cap_font = ImageFont.load_default()
    
    print(f"使用字体大小: {font_size}px, 白色区域高度: {caption_height}px")  # 调试信息

    # 获取最终文本尺寸
    try:
        bbox = draw_new.textbbox((0, 0), caption, font=cap_font)
        cap_w = bbox[2] - bbox[0]
        cap_h = bbox[3] - bbox[1]
    except AttributeError:
        cap_w, cap_h = draw_new.textsize(caption, font=cap_font)

    # 居中绘制 caption
    cap_x = (image.width - cap_w) // 2
    cap_y = image.height + (caption_height - cap_h) // 2
    draw_new.text((cap_x, cap_y), caption, fill="black", font=cap_font)

    # 保存
    if '.png' in ori_screenshot_path:
        image_path = ori_screenshot_path.replace('.png', '_highlight.png')
    elif '.jpeg' in ori_screenshot_path:
        image_path = ori_screenshot_path.replace('.jpeg', '_highlight.jpeg')
    else:
        image_path = ori_screenshot_path + "_highlight.png"

    new_image.save(image_path)

    return new_image, image_path


def draw_val_image(val_turns, ori_screenshot_path, x1, y1, x2, y2):
    print('绘制验证图像')
    # 打开截图
    image = Image.open(ori_screenshot_path)
    draw = ImageDraw.Draw(image)

    # 画红色矩形框
    try:
        draw.rectangle([x1, y1, x2, y2], outline="red", width=5)
    except:
        pass

    # 保存或显示图像
    val_image_highlight_path = ''

    if '.png' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.png', f'_val_highlight_{val_turns}.png'))
        val_image_highlight_path = ori_screenshot_path.replace('.png', f'_val_highlight_{val_turns}.png')
    elif '.jpeg' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.jpeg', f'_val_highlight_{val_turns}.jpeg'))
        val_image_highlight_path = ori_screenshot_path.replace('.jpeg', f'_val_highlight_{val_turns}.jpeg')
    # image.show()
    print(f'Val Image: {val_image_highlight_path}')

    return image, val_image_highlight_path

def draw_tgt_image(ori_screenshot_path, x1, y1, x2, y2):
    # 打开截图
    image = Image.open(ori_screenshot_path)
    draw = ImageDraw.Draw(image)

    # 画红色矩形框
    draw.rectangle([x1, y1, x2, y2], outline="red", width=5)

    # 保存或显示图像

    if '.png' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.png', '_tgt_highlight.png'))
    elif '.jpeg' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.jpeg', '_tgt_highlight.jpeg'))
    # image.show()

    return image

def draw_pre_image(ori_screenshot_path, x1, y1, x2, y2):
    # 打开截图
    image = Image.open(ori_screenshot_path)
    draw = ImageDraw.Draw(image)

    # 画红色矩形框
    draw.rectangle([x1, y1, x2, y2], outline="red", width=5)

    # 保存或显示图像

    if '.png' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.png', '_pre_highlight.png'))
    elif '.jpeg' in ori_screenshot_path:
        image.save(ori_screenshot_path.replace('.jpeg', '_pre_highlight.jpeg'))
    # image.show()

    return image

def ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path):
    # 1. 加载 JSON 文件
    ori_xml_file = load_ui_json(ori_xml_file_path)
    # 2. 指定路径
    ori_xpath_file = read_txt(ori_xpath_file_path)
    # 3. 查找目标控件
    element = find_element_by_full_path(ori_xml_file, ori_xpath_file)

    # print(element)
    # print(ui_key, ui_id)
    # 4. 打印结果
    if element:
        bounds = element.get("attributes", {}).get("bounds")
        print("找到旧版本控件 bounds:", bounds)
        parsed = parse_bounds(bounds)
        if parsed:
            x1, y1, x2, y2 = parsed
            print(f"旧版本控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("未找到指定路径的控件")
        logger.info(f"未找到指定路径的ori控件:{ori_xpath_file}")
        bounds = ''
        parsed = (0, 0 ,0, 0)
        x1, y1, x2, y2 = parsed
    # 5.绘制控件位置
    # image_highlight, image_path = draw_ori_image_new(ori_screenshot_path, x1, y1, x2, y2)
    image_highlight, image_path = draw_ori_image_with_caption(ori_screenshot_path, x1, y1, x2, y2)

    return bounds, image_highlight, image_path, ori_xpath_file

def tgt_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path):
    # 1. 加载 JSON 文件
    ori_xml_file = load_ui_json(ori_xml_file_path)
    # 2. 指定路径
    ori_xpath_file = read_txt(ori_xpath_file_path)
    # 3. 查找目标控件
    element = find_element_by_full_path(ori_xml_file, ori_xpath_file)


    # 4. 打印结果
    if element:
        bounds = element.get("attributes", {}).get("bounds")
        print("找到目标控件 bounds:", bounds)
        parsed = parse_bounds(bounds)
        if parsed:
            x1, y1, x2, y2 = parsed
            print(f"目标控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("未找到指定路径的控件")
        logger.info(f"未找到指定路径的tgt控件:{ori_xpath_file}")
        bounds = ''
        parsed = (0, 0 ,0, 0)
        x1, y1, x2, y2 = parsed
    # 5.绘制控件位置
    try:
        image_highlight = draw_tgt_image(ori_screenshot_path, x1, y1, x2, y2)
    except:
        pass

    return bounds, image_highlight, ori_xpath_file

def mark_pre_ui_position(ori_screenshot_path, ori_xml_file_path, pre_component_bounds):
    # 1. 加载 JSON 文件
    ori_xml_file = load_ui_json(ori_xml_file_path)
    # 2. 指定路径
    # ori_xpath_file = ori_xpath_file_path
    # 3. 查找目标控件
    # element = find_element_by_full_path(ori_xml_file, ori_xpath_file)


    # 4. 打印结果
    if pre_component_bounds:
        bounds = pre_component_bounds
        print("找到目标控件 bounds:", bounds)
        parsed = parse_bounds(bounds)
        if parsed:
            x1, y1, x2, y2 = parsed
            print(f"目标控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("未找到指定路径的控件")
        logger.info(f"未找到指定路径的pre控件:{pre_component_bounds}")
        bounds = ''
        parsed = (0, 0 ,0, 0)
        x1, y1, x2, y2 = parsed
    # 5.绘制控件位置
    try:
        image_highlight = draw_pre_image(ori_screenshot_path, x1, y1, x2, y2)
    except:
        pass

    return bounds, image_highlight, pre_component_bounds

def pre_val_ui_position(update_screenshot_path, update_xml_file_path, pre_gui_position, pre_gui_xpath, patch_no):
    # 1. 加载 JSON 文件
    ori_xml_file = load_ui_json(update_xml_file_path)
    # 2. 指定路径
    ori_xpath_file = pre_gui_xpath
    # 3. 查找目标控件
    # element = find_element_by_full_path(ori_xml_file, ori_xpath_file)
   
    # 4. 打印结果
    print(pre_gui_position, pre_gui_xpath)
    if pre_gui_position:
        # bounds = element.get("attributes", {}).get("bounds")
        # print("找到目标控件 bounds:", bounds)
        bounds = pre_gui_position
        parsed = parse_bounds(bounds)
        if parsed:
            x1, y1, x2, y2 = parsed
            print(f"目标控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("未找到指定路径的控件")
        logger.info("未找到指定路径的pre_val控件")
        parsed = (0, 0 ,0, 0)
        x1, y1, x2, y2 = parsed
    # 5.绘制控件位置
    try:
        image_highlight, image_path = draw_val_image(patch_no, update_screenshot_path, x1, y1, x2, y2)
    except Exception as e:
        print(e)
        pass

    return image_highlight, image_path



def parse_bounds(bounds_str):
    # print('打印字符串')
    if bounds_str[0] != '[':
        replace_str = bounds_str.split('[')[0]
        bounds_str = bounds_str.replace(replace_str,'[')
    if '```' in bounds_str:
        bounds_str = bounds_str.replace('```','').strip()
    # print(bounds_str)
    if '[' in bounds_str and ']' in bounds_str:
        return tuple(map(int, bounds_str.replace('[', '').replace(']', ',').split(',')[:4]))
    elif '(' in bounds_str and ')' in bounds_str:
        match = re.search(r'\((.*?)\)', bounds_str)
        if match:
            bounds = '(' + match.group(1) + ')'

        parsed = ast.literal_eval(bounds)
        return parsed


def find_element_by_bounds(data, target_bounds_str):
    matches = []
    print('test:')
    print(target_bounds_str)
    target_bounds = parse_bounds(target_bounds_str)

    def dfs(node, current_path):
        if not isinstance(node, dict):
            return
        
        attr = node.get('attributes', {})
        bounds = attr.get('bounds', '') or attr.get('origBounds', '')
        if bounds:
            current_bounds = parse_bounds(bounds)
            if current_bounds == target_bounds:
                matches.append(current_path)

        for i, child in enumerate(node.get('children', [])):
            child_type = child.get('attributes', {}).get('type', '__Unknown__')
            dfs(child, f"{current_path}/{child_type}[{i}]")

    # 👇 初始化路径从根节点开始
    root_type = data.get('attributes', {}).get('type', 'root')
    dfs(data, f"/{root_type}[0]")
    
    return matches



def pre_ui_position(instance_path, ori_gui_position, ori_image_highlight, ori_gui_xpath, ori_screenshot_path, updata_screenshot_path, updata_xml_file_path):

    update_xml_file = load_ui_json(updata_xml_file_path)
    update_image = Image.open(updata_screenshot_path)
    update_gui_xpath = ''
    updata_image_list = get_bug_scenarion_images(updata_screenshot_path, args)

    ori_image_highlight_path = ori_screenshot_path.replace('.png', '_highlight.png')
    ori_image_highlight_list = get_bug_scenarion_images(ori_image_highlight_path, args)

    system_prompt, user_prompt = gui_match_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, update_xml_file, updata_image_list)
    # logger.info(f'{system_prompt}')
    # logger.info(f'{user_prompt}')
    # return
    if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'deepseek' in args.base_model:
        
        result_dir = os.path.join(instance_path, args.output_dir)
        os.makedirs(result_dir, exist_ok=True)
        
        if os.path.isfile(os.path.join(result_dir, 'analyze_result.md')) and read_markdown(os.path.join(result_dir, 'analyze_result.md')) != '':
            print("文件存在")
            analyze_result = read_markdown(os.path.join(result_dir, 'analyze_result.md'))
        else:
            print("分析结果")
            if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
            if 'deepseek' in args.base_model:
                analyze_result, token_usage = deepseek_chat(system_prompt, user_prompt, args, 0.0, 1)
            analyze_result.replace('```result.md','').replace('```','')
            save_markdown(analyze_result, os.path.join(result_dir, 'analyze_result.md'))
            save_json_file(os.path.join(result_dir, 'token_usage.json'), token_usage)
        
        update_gui_position = analyze_result.split('### Updated_UI_Bounds')[-1].strip()

    # 4. 打印结果
    if update_gui_position:
        bounds = update_gui_position
        
        if '(' in bounds and ')' in bounds:
            match = re.search(r'\((.*?)\)', bounds)
            if match:
                bounds = '(' + match.group(1) + ')'
                print(bounds)  # 输出: 735,152,865,282
            print("找到控件 bounds:", bounds)
            parsed = ast.literal_eval(bounds)
        else:
            
            parsed = parse_bounds(bounds)

        if parsed:
            print(parsed)
            x1, y1, x2, y2 = parsed
            print(f"控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("Can't find the UI component bounds")

    # 5.绘制控件位置
    update_image_highlight, update_image_path = draw_image(updata_screenshot_path, x1, y1, x2, y2)

    # 6.输出控件路径
    paths = find_element_by_bounds(update_xml_file, update_gui_position)
    

    # 假设 matches 是路径列表
    if len(paths) == 0:
        logger.info('NULL Path')
        best_path = ''
    elif len(paths) == 1:
        best_path = paths[0]
    else:
        best_path = max(paths, key=lambda p: p.count('/')).replace('/[0]/','/')

    print(best_path)
    # paths = find_element_by_bounds(ui_data, target_bounds)
    update_ui_paths_dict = {}
    for index, path in enumerate(paths):
        update_ui_paths_dict[index+1] = path.replace('/[0]/','/')
    update_ui_paths_dict['best_path'] = best_path
    update_ui_paths_dict['best_path_bounds'] = parsed
    

    
    save_json_file(os.path.join(result_dir, 'pre_result.json'), update_ui_paths_dict)

    return update_gui_position, best_path, update_image_path
        

def val_ui_position(instance_path, ori_image_path, ori_gui_xpath, ori_gui_position, pre_image_highlight_path, pre_gui_xpath, pre_gui_position, updata_xml_file_path, updata_screenshot_path, val_turns):

    update_xml_file = load_ui_json(updata_xml_file_path)
    update_image = Image.open(updata_screenshot_path)
    update_gui_xpath = ''
    updata_image_list = get_bug_scenarion_images(updata_screenshot_path, args)

    if '.png' in ori_image_path:
        ori_image_highlight_path = ori_image_path.replace('.png', '_highlight.png')
    elif '.jpeg' in ori_image_path:
        ori_image_highlight_path = ori_image_path.replace('.jpeg', '_highlight.jpeg')
    print(f'ORI HIGH: {ori_image_highlight_path}')
    ori_image_highlight_list = get_bug_scenarion_images(ori_image_highlight_path, args)
    ori_gui_xpath = ori_gui_xpath
    ori_gui_position = ori_gui_position

    pre_image_highlight_path = pre_image_highlight_path
    pre_image_highlight_list = get_bug_scenarion_images(pre_image_highlight_path, args)
    pre_gui_xpath = pre_gui_xpath
    pre_gui_position = pre_gui_position

    system_prompt, user_prompt = gui_validate_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, pre_gui_position, pre_gui_xpath, pre_image_highlight_list, update_xml_file)
    # logger.info(f'{system_prompt}')
    # logger.info(f'{user_prompt}')
    # return
    if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'deepseek' in args.base_model:
        
        result_dir = os.path.join(instance_path, args.output_dir)
        os.makedirs(result_dir, exist_ok=True)

        val_result_file_path = os.path.join(result_dir, f'validate_result_{val_turns}.md')
        
        if os.path.isfile(val_result_file_path) and read_markdown(val_result_file_path) != '':
            print("Val文件存在")
            analyze_result = read_markdown(val_result_file_path)
        else:
            print("分析Val结果")
            if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
            if 'deepseek' in args.base_model:
                analyze_result, token_usage = deepseek_chat(system_prompt, user_prompt, args, 0.0, 1)
            analyze_result.replace('```result.md','').replace('```','')
            save_markdown(analyze_result, val_result_file_path)
            save_json_file(os.path.join(result_dir, f'token_usage_val_{val_turns}.json'), token_usage)
        
    
    if 'Match Correct' in analyze_result or 'Match Successful' in analyze_result:
        return '', '', ''
    else:
        pass
    
    update_gui_position = analyze_result.split('### Updated_UI_Bounds')[-1].strip()

    # 4. 打印结果
    if update_gui_position:
        bounds = update_gui_position
        
        if '(' in bounds and ')' in bounds:
            match = re.search(r'\((.*?)\)', bounds)
            if match:
                bounds = '(' + match.group(1) + ')'
                print(bounds)  # 输出: 735,152,865,282
            print("找到控件 bounds:", bounds)
            parsed = ast.literal_eval(bounds)
        else:
            
            parsed = parse_bounds(bounds)

        if parsed:
            print(parsed)
            x1, y1, x2, y2 = parsed
            print(f"控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("Can't find the UI component bounds")

    # 5.绘制控件位置
    # print(updata_screenshot_path)
    update_image_highlight, pre_image_highlight_path = draw_val_image(val_turns, updata_screenshot_path, x1, y1, x2, y2)

    # 6.输出控件路径
    paths = find_element_by_bounds(update_xml_file, update_gui_position)
    

    # 假设 matches 是路径列表
    if len(paths) == 0:
        logger.info('NULL Path')
        best_path = ''
    elif len(paths) == 1:
        best_path = paths[0]
    else:
        best_path = max(paths, key=lambda p: p.count('/')).replace('/[0]/','/')

    print(best_path)
    # paths = find_element_by_bounds(ui_data, target_bounds)
    update_ui_paths_dict = {}
    for index, path in enumerate(paths):
        update_ui_paths_dict[index+1] = path.replace('/[0]/','/')
    update_ui_paths_dict['best_path'] = best_path
    update_ui_paths_dict['best_path_bounds'] = parsed
    
    pre_image_highlight_path = pre_image_highlight_path
    pre_gui_position = parsed
    pre_gui_xpath = best_path
    
    
    save_json_file(os.path.join(result_dir, f'val_result_{val_turns}.json'), update_ui_paths_dict)

    return pre_image_highlight_path, pre_gui_position, pre_gui_xpath


def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

# def is_contained(inner, outer):
#     """判断 inner bounds 是否被 outer 完全包含"""
#     x1, y1, x2, y2 = inner
#     X1, Y1, X2, Y2 = outer
#     return X1 <= x1 and Y1 <= y1 and X2 >= x2 and Y2 >= y2

# def merge_duplicate_bounds(components_dict: Dict) -> List[Dict]:
#     """
#     合并相同的组件 bounds，去重，并去除作为父容器的组件，仅保留最底层组件。
#     """
#     unique_bounds = {}

#     if not isinstance(components_dict, dict):
#         print(f"Warning: components_dict is not a dict, got {type(components_dict)}")
#         return []

#     # Step 1: 过滤出有效 bounds 并去重
#     for comp_id, comp_info in components_dict.items():
#         if not isinstance(comp_info, dict):
#             logger.info(f"Warning: Component {comp_id} info is not a dict, got {type(comp_info)}: {comp_info}")
#             continue

#         bounds = comp_info.get('bounds', '')
#         if bounds and bounds != '[0,0][0,0]':
#             x1, y1, x2, y2 = parse_bounds(bounds)

#             if x2 > x1 and y2 > y1 and (x2 - x1) > 5 and (y2 - y1) > 5:
#                 bounds_key = f"{x1},{y1},{x2},{y2}"
#                 if bounds_key not in unique_bounds:
#                     unique_bounds[bounds_key] = {
#                         'bounds': (x1, y1, x2, y2),
#                         'info': comp_info,
#                         'original_id': comp_id
#                     }

#     all_items = list(unique_bounds.values())

#     # Step 2: 去除包含其他组件的“父组件”
#     to_remove = set()
#     for i, comp_i in enumerate(all_items):
#         for j, comp_j in enumerate(all_items):
#             if i == j:
#                 continue
#             bounds_i = comp_i['bounds']
#             bounds_j = comp_j['bounds']
#             # 如果 i 完全包含 j，且两者不是同一个组件
#             if is_contained(bounds_j, bounds_i):
#                 to_remove.add(i)  # i 是父组件，标记删除

#     filtered = [item for idx, item in enumerate(all_items) if idx not in to_remove]

#     print(f"Found {len(filtered)} bottom-level components after filtering containers (from {len(all_items)} unique bounds)")
#     return filtered

def merge_duplicate_bounds(components_dict: Dict) -> List[Dict]:
    """
    合并相同的组件bounds，避免重复标记
    
    Args:
        components_dict: 组件字典
        
    Returns:
        去重后的组件列表
    """
    unique_bounds = {}
    
    # 检查输入格式
    if not isinstance(components_dict, dict):
        print(f"Warning: components_dict is not a dict, got {type(components_dict)}")
        return []
    
    for comp_id, comp_info in components_dict.items():
        # 检查comp_info是否为字典
        if not isinstance(comp_info, dict):
            print(f"Warning: Component {comp_id} info is not a dict, got {type(comp_info)}: {comp_info}")
            continue
            
        bounds = comp_info.get('bounds', '')
        if bounds and bounds != '[0,0][0,0]':
            x1, y1, x2, y2 = parse_bounds(bounds)
            
            # 过滤无效或过小的bounds
            if x2 > x1 and y2 > y1 and (x2 - x1) > 5 and (y2 - y1) > 5:
                bounds_key = f"{x1},{y1},{x2},{y2}"
                
                if bounds_key not in unique_bounds:
                    unique_bounds[bounds_key] = {
                        'bounds': (x1, y1, x2, y2),
                        'info': comp_info,
                        'original_id': comp_id
                    }
    
    print(f"Found {len(unique_bounds)} unique bounds after merging duplicates")
    return list(unique_bounds.values())

def convert_simple_dict_to_components_format(simple_dict: Dict[str, str]) -> Dict:
    """
    将简单的xpath:bounds字典转换为标准的组件格式
    
    Args:
        simple_dict: 简单字典，格式为 {xpath: bounds_string}
        
    Returns:
        标准组件格式的字典
    """
    components_dict = {}
    
    for idx, (xpath, bounds) in enumerate(simple_dict.items()):
        if bounds and bounds != '[0,0][0,0]':
            components_dict[f"component_{idx}"] = {
                'xpath': xpath,
                'bounds': bounds,
                'resource-id': '',
                'class': '',
                'text': '',
                'content-desc': ''
            }

            # print(components_dict[f"component_{idx}"])
    
    return components_dict

def mark_all_components_bounds_in_screenshot(all_gui_components_dict: Union[Dict, str], 
                                           screenshot_path: str) -> Tuple[np.ndarray, str]:
    """
    在截图上标记所有组件的边界框和序号
    
    Args:
        all_gui_components_dict: 包含所有GUI组件信息的字典，支持多种格式：
                               1. 标准格式: {component_id: {xpath, bounds, ...}}
                               2. 简单格式: {xpath: bounds_string}
                               3. JSON字符串
                               4. JSON文件路径
        screenshot_path: 原始截图路径
        
    Returns:
        (marked_image, marked_image_path): 标记后的图像数组和保存路径
    """
    try:
        # 处理不同类型的输入
        components_dict = None
        
        if isinstance(all_gui_components_dict, str):
            # 如果是字符串，尝试判断是JSON字符串还是文件路径
            if os.path.exists(all_gui_components_dict):
                # 是文件路径
                print(f"Loading components from file: {all_gui_components_dict}")
                components_dict = extract_all_gui_components_from_json(all_gui_components_dict)
            else:
                # 可能是JSON字符串
                try:
                    print("Parsing components from JSON string")
                    components_dict = json.loads(all_gui_components_dict)
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON string: {e}")
                    return np.array([]), ""
        elif isinstance(all_gui_components_dict, dict):
            components_dict = all_gui_components_dict
        else:
            print(f"Unsupported input type: {type(all_gui_components_dict)}")
            return np.array([]), ""
        
        if not components_dict:
            print("No components data available")
            return np.array([]), ""
        
        print(f"Processing {len(components_dict)} components")
        
        # 检查数据格式并转换
        # 检查是否为简单格式 (xpath: bounds_string)
        first_key = list(components_dict.keys())[0]
        first_value = components_dict[first_key]
        
        if isinstance(first_value, str):
            # 简单格式：{xpath: bounds_string}
            print("Detected simple format (xpath: bounds_string), converting...")
            components_dict = convert_simple_dict_to_components_format(components_dict)
            print(f"Converted to {len(components_dict)} components")

            # print(components_dict)
        
        # 读取原始截图
        image = cv2.imread(screenshot_path)
        if image is None:
            raise ValueError(f"Cannot read image from {screenshot_path}")
        
        # 转换为RGB格式 (OpenCV默认是BGR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 合并重复的bounds
        unique_components = merge_duplicate_bounds(components_dict)

        # print(unique_components)
        
        if not unique_components:
            print("No valid components found to mark")
            return image_rgb, screenshot_path
        
        # 使用PIL进行绘制，以支持更好的字体渲染
        pil_image = Image.fromarray(image_rgb)
        draw = ImageDraw.Draw(pil_image)

        # 尝试加载字体，如果失败则使用默认字体
        try:
            font_base_path = "arial.ttf"
            if not os.path.exists(font_base_path):
                font_base_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        except:
            font_base_path = None
        
        
        # 绘制每个组件的边界框和序号
        # 绘制每个组件的边界框和序号（跳过小组件）
        marked_components_dict = {}
        for idx, component in enumerate(unique_components):
            x1, y1, x2, y2 = component['bounds']
            w, h = x2 - x1, y2 - y1

            # 如果组件数目太多，例如多于40个，则进行过滤，跳过非常小的组件（避免编号混乱）
            ui_size = w*h
            if len(unique_components) > 60:
                # logger.info(f'组件数目{len(unique_components)}')
                if ui_size <= 1000 or w <= 30 or h <= 30:
                    # 仍然绘制边框用于参考
                    # draw.rectangle([x1, y1, x2, y2], outline='green', width=2)
                    logger.info(f'太小的组件{idx}, 面积{ui_size}, {component}')
                    continue

            diag = sqrt(w**2 + h**2)
            font_size = int(max(18, min(48, diag * 0.18)))

            # 加载字体
            try:
                font = ImageFont.truetype(font_base_path, font_size)
            except:
                font = ImageFont.load_default()

            # 编号标签
            label = str(idx + 1)
            marked_components_dict[label] = {}
            marked_components_dict[label]['bounds'] = f'[{x1},{y1}][{x2},{y2}]'
            marked_components_dict[label]['xpath'] = component['info']['xpath']

            # logger.info(f'{component}')

            # 获取文本尺寸
            if font:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            else:
                text_w, text_h = 20, 20

            # 设置文本位置：右上角
            padding = 4
            text_x = x2 - text_w - padding if (x2 - x1) >= text_w + 8 else x1 + padding
            text_y = y1 + padding
            bg_coords = [text_x - padding, text_y - padding, text_x + text_w + padding, text_y + text_h + padding]

            # 绘制边框
            draw.rectangle([x1, y1, x2, y2], outline='green', width=3)

            # 绘制背景和编号
            draw.rectangle(bg_coords, fill='green')
            draw.text((text_x, text_y), label, fill='white', font=font)
                
        # 转换回numpy数组
        marked_image = np.array(pil_image)
        
        # 生成保存路径
        base_path = os.path.splitext(screenshot_path)[0]
        marked_screenshot_path = f"{base_path}_marked_components_highlight.jpeg"
        marked_components_dict_path = f"{base_path}_marked_components_highlight.json"
        
        # 保存标记后的图像
        marked_image_bgr = cv2.cvtColor(marked_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(marked_screenshot_path, marked_image_bgr)
        save_json_file(marked_components_dict_path, marked_components_dict)
        
        print(f"Successfully marked {len(unique_components)} components")
        print(f"Marked screenshot saved to: {marked_screenshot_path}")
        
        return marked_image, marked_screenshot_path, marked_components_dict
        
    except Exception as e:
        print(f"Error in mark_all_components_bounds_in_screenshot: {e}")
        import traceback
        traceback.print_exc()
        
        # 返回原始图像作为fallback
        try:
            original_image = cv2.imread(screenshot_path)
            if original_image is not None:
                original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
                return original_image_rgb, screenshot_path
        except:
            pass
        
        # 如果连原始图像都无法读取，返回空数组
        return np.array([]), ""



def mark_all_components_bounds_in_screenshot_alpha(
    all_gui_components_dict: Union[Dict, str], 
    screenshot_path: str,
    bg_color: Tuple[int, int] = (0, 128, 0),   # 背景颜色 (R,G,B)
    bg_alpha: int = 160                        # 背景透明度 (0-255)
) -> Tuple[np.ndarray, str, dict]:
    """
    在截图上标记所有组件的边界框和序号（编号背景半透明）
    
    Args:
        all_gui_components_dict: 包含所有GUI组件信息的字典，支持多种格式：
                               1. 标准格式: {component_id: {xpath, bounds, ...}}
                               2. 简单格式: {xpath: bounds_string}
                               3. JSON字符串
                               4. JSON文件路径
        screenshot_path: 原始截图路径
        bg_color: 背景矩形颜色 (R,G,B)
        bg_alpha: 背景矩形透明度 0=完全透明, 255=不透明
        
    Returns:
        (marked_image, marked_image_path, marked_components_dict)
    """
    try:
        # 处理输入
        components_dict = None
        if isinstance(all_gui_components_dict, str):
            if os.path.exists(all_gui_components_dict):
                print(f"Loading components from file: {all_gui_components_dict}")
                components_dict = extract_all_gui_components_from_json(all_gui_components_dict)
            else:
                try:
                    print("Parsing components from JSON string")
                    components_dict = json.loads(all_gui_components_dict)
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON string: {e}")
                    return np.array([]), ""
        elif isinstance(all_gui_components_dict, dict):
            components_dict = all_gui_components_dict
        else:
            print(f"Unsupported input type: {type(all_gui_components_dict)}")
            return np.array([]), ""
        
        if not components_dict:
            print("No components data available")
            return np.array([]), ""
        
        print(f"Processing {len(components_dict)} components")
        
        # 检查格式
        first_key = list(components_dict.keys())[0]
        first_value = components_dict[first_key]
        if isinstance(first_value, str):
            print("Detected simple format (xpath: bounds_string), converting...")
            components_dict = convert_simple_dict_to_components_format(components_dict)
            print(f"Converted to {len(components_dict)} components")
        
        # 读取截图
        image = cv2.imread(screenshot_path)
        if image is None:
            raise ValueError(f"Cannot read image from {screenshot_path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 去重
        unique_components = merge_duplicate_bounds(components_dict)
        if not unique_components:
            print("No valid components found to mark")
            return image_rgb, screenshot_path, {}
        
        # 转换为PIL RGBA
        pil_image = Image.fromarray(image_rgb).convert("RGBA")
        draw = ImageDraw.Draw(pil_image)

        # 字体
        try:
            font_base_path = "arial.ttf"
            if not os.path.exists(font_base_path):
                font_base_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        except:
            font_base_path = None
        
        marked_components_dict = {}
        for idx, component in enumerate(unique_components):
            x1, y1, x2, y2 = component['bounds']
            w, h = x2 - x1, y2 - y1

            ui_size = w * h
            if len(unique_components) > 60:
                # logger.info(f'组件数目{len(unique_components)}')
                if ui_size <= 1000 or w <= 30 or h <= 30:
                    logger.info(f'太小的组件{idx}, 面积{ui_size}, {component}')
                    continue

            diag = sqrt(w**2 + h**2)
            font_size = int(max(18, min(48, diag * 0.18)))
            try:
                font = ImageFont.truetype(font_base_path, font_size)
            except:
                font = ImageFont.load_default()

            label = str(idx + 1)
            marked_components_dict[label] = {
                "bounds": f"[{x1},{y1}][{x2},{y2}]",
                "xpath": component['info']['xpath']
            }

            if font:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            else:
                text_w, text_h = 20, 20

            padding = 4
            text_x = x2 - text_w - padding if (x2 - x1) >= text_w + 8 else x1 + padding
            text_y = y1 + padding
            bg_coords = [text_x - padding, text_y - padding, text_x + text_w + padding, text_y + text_h + padding]

            # 边框
            draw.rectangle([x1, y1, x2, y2], outline='green', width=3)

            # 半透明背景
            overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle(bg_coords, fill=(*bg_color, bg_alpha))
            pil_image = Image.alpha_composite(pil_image, overlay)

            # 文字
            draw = ImageDraw.Draw(pil_image)
            draw.text((text_x, text_y), label, fill='white', font=font)
                
        marked_image = np.array(pil_image.convert("RGB"))
        
        base_path = os.path.splitext(screenshot_path)[0]
        marked_screenshot_path = f"{base_path}_marked_components_highlight.jpeg"
        marked_components_dict_path = f"{base_path}_marked_components_highlight.json"
        
        marked_image_bgr = cv2.cvtColor(marked_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(marked_screenshot_path, marked_image_bgr)
        save_json_file(marked_components_dict_path, marked_components_dict)
        
        print(f"Successfully marked {len(unique_components)} components")
        print(f"Marked screenshot saved to: {marked_screenshot_path}")
        
        return marked_image, marked_screenshot_path, marked_components_dict
    
    except Exception as e:
        print(f"Error in mark_all_components_bounds_in_screenshot: {e}")
        import traceback
        traceback.print_exc()
        
        try:
            original_image = cv2.imread(screenshot_path)
            if original_image is not None:
                original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
                return original_image_rgb, screenshot_path, {}
        except:
            pass
        
        return np.array([]), "", {}


def mark_all_components_bounds_in_screenshot_alpha_outside(
    all_gui_components_dict: Union[Dict, str], 
    screenshot_path: str,
    bg_color: Tuple[int, int] = (0, 128, 0),   # 背景颜色 (R,G,B)
    bg_alpha: int = 160                        # 背景透明度 (0-255)
) -> Tuple[np.ndarray, str, dict]:
    """
    在截图上标记所有组件的边界框和序号（编号背景半透明，标号在框外右上角）
    
    Args:
        all_gui_components_dict: 包含所有GUI组件信息的字典，支持多种格式：
                               1. 标准格式: {component_id: {xpath, bounds, ...}}
                               2. 简单格式: {xpath: bounds_string}
                               3. JSON字符串
                               4. JSON文件路径
        screenshot_path: 原始截图路径
        bg_color: 背景矩形颜色 (R,G,B)
        bg_alpha: 背景矩形透明度 0=完全透明, 255=不透明
        
    Returns:
        (marked_image, marked_image_path, marked_components_dict)
    """
    try:
        # 处理输入
        components_dict = None
        if isinstance(all_gui_components_dict, str):
            if os.path.exists(all_gui_components_dict):
                print(f"Loading components from file: {all_gui_components_dict}")
                components_dict = extract_all_gui_components_from_json(all_gui_components_dict)
            else:
                try:
                    print("Parsing components from JSON string")
                    components_dict = json.loads(all_gui_components_dict)
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON string: {e}")
                    return np.array([]), ""
        elif isinstance(all_gui_components_dict, dict):
            components_dict = all_gui_components_dict
        else:
            print(f"Unsupported input type: {type(all_gui_components_dict)}")
            return np.array([]), ""
        
        if not components_dict:
            print("No components data available")
            return np.array([]), ""
        
        print(f"Processing {len(components_dict)} components")
        
        # 检查格式
        first_key = list(components_dict.keys())[0]
        first_value = components_dict[first_key]
        if isinstance(first_value, str):
            print("Detected simple format (xpath: bounds_string), converting...")
            components_dict = convert_simple_dict_to_components_format(components_dict)
            print(f"Converted to {len(components_dict)} components")
        
        # 读取截图
        image = cv2.imread(screenshot_path)
        if image is None:
            raise ValueError(f"Cannot read image from {screenshot_path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 去重
        unique_components = merge_duplicate_bounds(components_dict)
        if not unique_components:
            print("No valid components found to mark")
            return image_rgb, screenshot_path, {}
        
        # 转换为PIL RGBA
        pil_image = Image.fromarray(image_rgb).convert("RGBA")
        draw = ImageDraw.Draw(pil_image)

        # 字体
        try:
            font_base_path = "arial.ttf"
            if not os.path.exists(font_base_path):
                font_base_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        except:
            font_base_path = None
        
        marked_components_dict = {}
        image_width, image_height = pil_image.size
        
        for idx, component in enumerate(unique_components):
            x1, y1, x2, y2 = component['bounds']
            w, h = x2 - x1, y2 - y1

            ui_size = w * h
            if len(unique_components) > 60:
                # logger.info(f'组件数目{len(unique_components)}')
                if ui_size <= 1000 or w <= 30 or h <= 30:
                    logger.info(f'太小的组件{idx}, 面积{ui_size}, {component}')
                    continue

            diag = sqrt(w**2 + h**2)
            font_size = int(max(18, min(48, diag * 0.18)))
            try:
                font = ImageFont.truetype(font_base_path, font_size)
            except:
                font = ImageFont.load_default()

            label = str(idx + 1)
            marked_components_dict[label] = {
                "bounds": f"[{x1},{y1}][{x2},{y2}]",
                "xpath": component['info']['xpath']
            }

            # 计算文字尺寸
            if font:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            else:
                text_w, text_h = 20, 20

            padding = 4
            
            # 将标号绘制到组件框外部右上角
            # 标号位置：组件框右边界外侧，顶部对齐
            text_x = x2 + padding  # 在组件框右边界外侧
            text_y = y1  # 与组件框顶部对齐
            
            # 边界检查：如果文字超出图像边界，调整位置
            if text_x + text_w > image_width:
                # 如果右侧超出边界，放在组件框左侧
                text_x = x1 - text_w - padding
                if text_x < 0:
                    # 如果左侧也超出边界，放在组件框内部右上角（原始位置）
                    text_x = x2 - text_w - padding if (x2 - x1) >= text_w + 8 else x1 + padding
            
            # 垂直边界检查
            if text_y + text_h > image_height:
                text_y = image_height - text_h - padding
            
            if text_y < 0:
                text_y = padding

            # 背景矩形坐标
            bg_coords = [
                text_x - padding, 
                text_y - padding, 
                text_x + text_w + padding, 
                text_y + text_h + padding
            ]

            # 绘制组件边框
            draw.rectangle([x1, y1, x2, y2], outline='green', width=3)

            # 绘制半透明背景
            overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle(bg_coords, fill=(*bg_color, bg_alpha))
            pil_image = Image.alpha_composite(pil_image, overlay)

            # 绘制文字
            draw = ImageDraw.Draw(pil_image)
            draw.text((text_x, text_y), label, fill='white', font=font)
                
        marked_image = np.array(pil_image.convert("RGB"))
        
        base_path = os.path.splitext(screenshot_path)[0]
        marked_screenshot_path = f"{base_path}_marked_components_highlight.jpeg"
        marked_components_dict_path = f"{base_path}_marked_components_highlight.json"
        
        marked_image_bgr = cv2.cvtColor(marked_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(marked_screenshot_path, marked_image_bgr)
        save_json_file(marked_components_dict_path, marked_components_dict)
        
        print(f"Successfully marked {len(unique_components)} components")
        print(f"Marked screenshot saved to: {marked_screenshot_path}")
        
        return marked_image, marked_screenshot_path, marked_components_dict
    
    except Exception as e:
        print(f"Error in mark_all_components_bounds_in_screenshot: {e}")
        import traceback
        traceback.print_exc()
        
        try:
            original_image = cv2.imread(screenshot_path)
            if original_image is not None:
                original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
                return original_image_rgb, screenshot_path, {}
        except:
            pass
        
        return np.array([]), "", {}

def mark_all_components_bounds_in_screenshot_alpha_inoutside(
    all_gui_components_dict: Union[Dict, str], 
    screenshot_path: str,
    bg_color: Tuple[int, int] = (0, 128, 0),   # 背景颜色 (R,G,B)
    bg_alpha: int = 160                        # 背景透明度 (0-255)
) -> Tuple[np.ndarray, str, dict]:
    """
    在截图上标记所有组件的边界框和序号（编号背景半透明，标号在框外右上角）
    
    Args:
        all_gui_components_dict: 包含所有GUI组件信息的字典，支持多种格式：
                               1. 标准格式: {component_id: {xpath, bounds, ...}}
                               2. 简单格式: {xpath: bounds_string}
                               3. JSON字符串
                               4. JSON文件路径
        screenshot_path: 原始截图路径
        bg_color: 背景矩形颜色 (R,G,B)
        bg_alpha: 背景矩形透明度 0=完全透明, 255=不透明
        
    Returns:
        (marked_image, marked_image_path, marked_components_dict)
    """
    try:
        # 处理输入
        components_dict = None
        if isinstance(all_gui_components_dict, str):
            if os.path.exists(all_gui_components_dict):
                print(f"Loading components from file: {all_gui_components_dict}")
                components_dict = extract_all_gui_components_from_json(all_gui_components_dict)
            else:
                try:
                    print("Parsing components from JSON string")
                    components_dict = json.loads(all_gui_components_dict)
                except json.JSONDecodeError as e:
                    print(f"Failed to parse JSON string: {e}")
                    return np.array([]), ""
        elif isinstance(all_gui_components_dict, dict):
            components_dict = all_gui_components_dict
        else:
            print(f"Unsupported input type: {type(all_gui_components_dict)}")
            return np.array([]), ""
        
        if not components_dict:
            print("No components data available")
            return np.array([]), ""
        
        print(f"Processing {len(components_dict)} components")
        
        # 检查格式
        first_key = list(components_dict.keys())[0]
        first_value = components_dict[first_key]
        if isinstance(first_value, str):
            print("Detected simple format (xpath: bounds_string), converting...")
            components_dict = convert_simple_dict_to_components_format(components_dict)
            print(f"Converted to {len(components_dict)} components")
        
        # 读取截图
        image = cv2.imread(screenshot_path)
        if image is None:
            raise ValueError(f"Cannot read image from {screenshot_path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 去重
        unique_components = merge_duplicate_bounds(components_dict)
        if not unique_components:
            print("No valid components found to mark")
            return image_rgb, screenshot_path, {}
        
        # 转换为PIL RGBA
        pil_image = Image.fromarray(image_rgb).convert("RGBA")
        draw = ImageDraw.Draw(pil_image)

        # 字体
        try:
            font_base_path = "arial.ttf"
            if not os.path.exists(font_base_path):
                font_base_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        except:
            font_base_path = None
        
        marked_components_dict = {}
        image_width, image_height = pil_image.size
        
        for idx, component in enumerate(unique_components):
            x1, y1, x2, y2 = component['bounds']
            w, h = x2 - x1, y2 - y1

            ui_size = w * h
            if len(unique_components) > 60:
                # logger.info(f'组件数目{len(unique_components)}')
                if ui_size <= 1000 or w <= 30 or h <= 30:
                    logger.info(f'太小的组件{idx}, 面积{ui_size}, {component}')
                    continue

            diag = sqrt(w**2 + h**2)
            font_size = int(max(18, min(48, diag * 0.18)))
            try:
                font = ImageFont.truetype(font_base_path, font_size)
            except:
                font = ImageFont.load_default()

            label = str(idx + 1)
            marked_components_dict[label] = {
                "bounds": f"[{x1},{y1}][{x2},{y2}]",
                "xpath": component['info']['xpath']
            }

            # 计算文字尺寸
            if font:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            else:
                text_w, text_h = 20, 20

            padding = 4
            
            # 智能选择标号位置：根据组件大小和标号遮挡比例
            label_area = (text_w + 2 * padding) * (text_h + 2 * padding)
            component_area = w * h
            occlusion_ratio = label_area / component_area if component_area > 0 else 1
            
            # 定义阈值：
            # 1. 如果组件面积小于某个值，或者标号遮挡比例超过阈值，放在外部
            # 2. 否则放在内部
            min_area_threshold = 10000  # 最小面积阈值（像素）
            max_occlusion_ratio = 0.15  # 最大遮挡比例（15%）
            
            use_external_position = (
                component_area < min_area_threshold or 
                occlusion_ratio > max_occlusion_ratio or
                w < text_w + 16 or  # 组件宽度不够放标号
                h < text_h + 16     # 组件高度不够放标号
            )
            
            if use_external_position:
                # 外部位置：组件框右上角外侧
                text_x = x2 + padding
                text_y = y1
                
                # 边界检查：如果文字超出图像边界，调整位置
                if text_x + text_w > image_width:
                    # 如果右侧超出边界，尝试放在组件框左侧
                    text_x = x1 - text_w - padding
                    if text_x < 0:
                        # 如果左侧也超出边界，尝试放在组件框上方
                        text_x = x1
                        text_y = y1 - text_h - padding
                        if text_y < 0:
                            # 如果上方也不够，放在组件框下方
                            text_x = x1
                            text_y = y2 + padding
                            if text_y + text_h > image_height:
                                # 最后回退到内部右上角
                                text_x = x2 - text_w - padding if (x2 - x1) >= text_w + 8 else x1 + padding
                                text_y = y1 + padding
            else:
                # 内部位置：组件框内部右上角
                text_x = x2 - text_w - padding if (x2 - x1) >= text_w + 8 else x1 + padding
                text_y = y1 + padding
            
            # 最终边界检查
            if text_y + text_h > image_height:
                text_y = image_height - text_h - padding
            if text_y < 0:
                text_y = padding
            if text_x < 0:
                text_x = padding
            if text_x + text_w > image_width:
                text_x = image_width - text_w - padding

            # 背景矩形坐标
            bg_coords = [
                text_x - padding, 
                text_y - padding, 
                text_x + text_w + padding, 
                text_y + text_h + padding
            ]

            # 绘制组件边框
            draw.rectangle([x1, y1, x2, y2], outline='green', width=3)

            # 绘制半透明背景
            overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            overlay_draw.rectangle(bg_coords, fill=(*bg_color, bg_alpha))
            pil_image = Image.alpha_composite(pil_image, overlay)

            # 绘制文字
            draw = ImageDraw.Draw(pil_image)
            draw.text((text_x, text_y), label, fill='white', font=font)
                
        marked_image = np.array(pil_image.convert("RGB"))
        
        if args.reranking == 'OPEN':
            base_path = os.path.splitext(screenshot_path)[0]
            marked_screenshot_path = f"{base_path}_marked_components_highlight_rank.jpeg"
            marked_components_dict_path = f"{base_path}_marked_components_highlight_rank.json"
        else:
            base_path = os.path.splitext(screenshot_path)[0]
            marked_screenshot_path = f"{base_path}_marked_components_highlight.jpeg"
            marked_components_dict_path = f"{base_path}_marked_components_highlight.json"
        
        marked_image_bgr = cv2.cvtColor(marked_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(marked_screenshot_path, marked_image_bgr)
        save_json_file(marked_components_dict_path, marked_components_dict)
        
        print(f"Successfully marked {len(unique_components)} components")
        print(f"Marked screenshot saved to: {marked_screenshot_path}")
        
        return marked_image, marked_screenshot_path, marked_components_dict
    
    except Exception as e:
        print(f"Error in mark_all_components_bounds_in_screenshot: {e}")
        import traceback
        traceback.print_exc()
        
        try:
            original_image = cv2.imread(screenshot_path)
            if original_image is not None:
                original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
                return original_image_rgb, screenshot_path, {}
        except:
            pass
        
        return np.array([]), "", {}

def gui_match():

    patch_dict = {}

    # patch_candidates_file = os.listdir(args.patch_dir)
    patch_candidates_dict = read_json(args.patch_dir)

    task_instances = os.listdir(args.task_dir)
    success_fixes = 0
    pre_success_fixes = 0
    val_success_fixes = 0

    # load qwen model
    if 'Qwen' in args.base_model:
        if '7B' in args.base_model or '3B' in args.base_model:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.base_model, torch_dtype="auto", device_map="auto"
            )
        else:
            # 量化配置：启用 8bit 加载
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,
                llm_int8_skip_modules=None,
                llm_int8_enable_fp32_cpu_offload=False  # 如果内存不够，可以设为 True
            )

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.base_model,
                quantization_config=bnb_config,
                device_map="auto",  # 注意：8bit 只能配合 auto 或具体 device map
            )

            # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            #     args.base_model,
            #     torch_dtype=torch.bfloat16,
            #     attn_implementation="flash_attention_2",
            #     # device_map="auto",
            #     device_map={"": "cuda:0"},    # ✅ 强制全放进 GPU
            #     max_memory={0: "46GiB"},      # ✅ 明确最大显存占用
            # )

        min_pixels = 720 * 28 * 28
        max_pixels = 1920 * 28 * 28

        processor = AutoProcessor.from_pretrained(
            args.base_model, min_pixels=min_pixels, max_pixels=max_pixels
        )
        # processor = AutoProcessor.from_pretrained(args.base_model)

    for instance_no, instance in enumerate(task_instances):
        # if instance == '834ec68d2b2c4014bad85ff85c23570b':
        #     pass
        # else:
        #     continue
        
        print(f'{instance_no+1}/{len(task_instances)} - {instance}')
        logger.info(f'{instance_no+1}/{len(task_instances)} - {instance}')

        instance_path = os.path.join(args.task_dir, instance)
        print(instance_path)
        logger.info(f'{instance_path}')

        ori_file_lists = [file_name for file_name in os.listdir(instance_path) if 'original.' in file_name and 'highlight' not in file_name]
        ori_screenshot_file_name = [file_name for file_name in ori_file_lists if '.png' in file_name or '.jpeg' in file_name]
        ori_screenshot_path = os.path.join(instance_path, ori_screenshot_file_name[0])
        ori_xml_file_path = os.path.join(instance_path, "original.json")
        ori_xpath_file_path = os.path.join(instance_path, "original.txt")

        

        pre_file_path = os.path.join(instance_path, args.output_dir, "pre_result.json")
        tgt_file_path = os.path.join(instance_path, "result.txt")

        update_screenshot_lists = sorted([file_name for file_name in os.listdir(instance_path) if '.jpeg' in file_name and 'highlight' not in file_name and 'original' not in file_name])


            
            
        update_screenshot_path = os.path.join(instance_path, update_screenshot_lists[0])
        update_xml_file_path = os.path.join(instance_path, update_screenshot_lists[0].replace('.jpeg', '.json'))


        ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
        tgt_gui_position, tgt_image_highlight, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)


        # demo run, please ignore...
        # patch_dict[instance] = {}
        # for i in range(1, 5):
        #     patch_dict[instance][i] = {}
        #     patch_dict[instance][i]['bounds'] = ori_gui_position
        #     patch_dict[instance][i]['xpath'] = ori_gui_xpath

        #     if i == 1:
        #         patch_dict[instance][i]['bounds'] = "[1,100][200,300]"
        #         patch_dict[instance][i]['xpath'] = ori_gui_xpath

        #     if i == 2:
        #         patch_dict[instance][i]['bounds'] = "[200,400][600,700]"
        #         patch_dict[instance][i]['xpath'] = ori_gui_xpath
        
        #     if i == 3:
        #         patch_dict[instance][i]['bounds'] = tgt_gui_position
        #         patch_dict[instance][i]['xpath'] = tgt_gui_xpath

        # continue


        ori_image_highlight_list = get_bug_scenarion_images(ori_image_highlight_path, args)

        val_ui_bounds = ''
        val_ui_path = ''

        val_result_dict = {}
        val_result_dict_file_path = os.path.join(instance_path, args.output_dir, "val_result_dict.json")

        if os.path.isfile(val_result_dict_file_path):

            val_result_dict = read_json(val_result_dict_file_path)
            val_patch_no_list = [no for no in val_result_dict.keys()]
            patch_no = val_patch_no_list[-1]

            pre_gui_position = val_result_dict[patch_no]['pre_gui_position']
            pre_gui_xpath = val_result_dict[patch_no]['pre_gui_xpath']
            tgt_gui_position = val_result_dict[patch_no]['tgt_gui_bounds']
            tgt_gui_xpath = val_result_dict[patch_no]['tgt_gui_xpath'] 

            val_ui_bounds = val_result_dict[patch_no]['val_gui_bounds']
            val_ui_path = val_result_dict[patch_no]['val_gui_xpath']

            analyze_result = val_result_dict[patch_no]['llm_analyze']
            token_usage = val_result_dict[patch_no]['llm_token']

            # logger.info(f'Val Result:\n {analyze_result}')

        if instance:
        # else:
            for patch_no in patch_candidates_dict[instance].keys():
                patch_no_dict = patch_candidates_dict[instance][patch_no]
                pre_no = patch_no
                pre_gui_position = patch_no_dict['bounds']
                pre_gui_xpath = patch_no_dict['xpath']

                # val_ui_bounds = pre_gui_position
                # val_ui_path = pre_gui_xpath

                pre_image_highlight, pre_image_highlight_path = pre_val_ui_position(update_screenshot_path, update_xml_file_path, pre_gui_position, pre_gui_xpath, patch_no)

                
                pre_image_highlight_list = get_bug_scenarion_images(pre_image_highlight_path, args)

                logger.info(f'Patch No: {patch_no}')
                logger.info(f'ORI IMAGE: {ori_image_highlight_path}')
                logger.info(f'PRE IMAGE: {pre_image_highlight_path}')

                match_result = ''
                system_prompt, user_prompt = ori_pre_prompt_construction(ori_image_highlight_list, pre_image_highlight_list, ori_gui_position, pre_gui_position, ori_gui_xpath, pre_gui_xpath)
                # logger.info(f'{system_prompt}')
                # logger.info(f'{user_prompt}')
                # return
                analyze_result = ''
                token_usage = ''
                if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'Qwen' in args.base_model:
                    
                    result_dir = os.path.join(instance_path, args.output_dir)
                    os.makedirs(result_dir, exist_ok=True)

                    
                    if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                        analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
                    if 'Qwen' in args.base_model:
                        max_tries = 5
                        for i in range(0, max_tries):
                            logger.info(f'Request Time: {i+1}')
                            try:
                                analyze_result, token_usage = qwen_chat(system_prompt, user_prompt, args, model, processor)
                                if len(analyze_result.split('\n')) > 5:
                                    break
                                else:
                                    logger.info(f'Fail Response:\n {analyze_result}')
                                    logger.info(f'Try Again')
                            except Exception as e:
                                logger.info(f'Error: {e}')


                    logger.info(f'Val Result:\n {analyze_result}')

                    val_result_dict[patch_no] = {}
                    val_result_dict[patch_no]['pre_gui_position'] = pre_gui_position
                    val_result_dict[patch_no]['pre_gui_xpath'] = pre_gui_xpath
                    val_result_dict[patch_no]['tgt_gui_bounds'] = tgt_gui_position
                    val_result_dict[patch_no]['tgt_gui_xpath'] = tgt_gui_xpath
                    val_result_dict[patch_no]['val_gui_bounds'] = val_ui_bounds
                    val_result_dict[patch_no]['val_gui_xpath'] = val_ui_path
                    val_result_dict[patch_no]['llm_analyze'] = analyze_result
                    val_result_dict[patch_no]['llm_token'] = token_usage

                    

                    if '[Match Success]' in analyze_result:
                        val_ui_bounds = pre_gui_position
                        val_ui_path = pre_gui_xpath
                        val_result_dict[patch_no]['val_gui_bounds'] = val_ui_bounds
                        val_result_dict[patch_no]['val_gui_xpath'] = val_ui_path
                        break

                        
                        


                

            save_json_file(val_result_dict_file_path, val_result_dict)

        pre_ui_bounds = pre_gui_position
        pre_ui_path = pre_gui_xpath
        tgt_ui_bounds = tgt_gui_position
        tgt_ui_path = tgt_gui_xpath
        val_ui_bounds = val_ui_bounds
        val_ui_path = val_ui_path
        logger.info(f"PRE_UI_bounds: {pre_ui_bounds}, PRE_UI_PATH: {pre_ui_path.replace('[0]','').replace('//','/')}")
        logger.info(f"VAL_UI_bounds: {val_ui_bounds}, VAL_UI_PATH: {val_ui_path.replace('[0]','').replace('//','/')}")
        logger.info(f"TGT_UI_bounds: {tgt_ui_bounds}, TGT_UI_PATH: {tgt_ui_path}")

        

        if pre_ui_bounds == tgt_ui_bounds or val_ui_bounds == tgt_ui_bounds:
            match_result = 'YES'
            success_fixes += 1
            if pre_ui_bounds == tgt_ui_bounds:
                pre_success_fixes += 1
                if val_ui_bounds != tgt_ui_bounds:
                    logger.info('False Positive')

            if val_ui_bounds == tgt_ui_bounds:
                val_success_fixes += 1
            

                
        else:
            match_result = 'NO'
            if '[Match Success]' in analyze_result:
                logger.info('False Positive ++')

        logger.info(f"MATCH RESULT = {match_result}")


    logger.info(f"Resolved/All={success_fixes}/{len(task_instances)}, ACC={success_fixes/len(task_instances)*100}%")
    logger.info(f"pre_success_fixes={pre_success_fixes}")
    logger.info(f"val_success_fixes={val_success_fixes}")
    # save_json_file(os.path.join(args.patch_dir, 'patches_demo.json'), patch_dict)
    return

# def is_bounds_overlap_or_contained(b1, b2):
#     try:
#         x11, y11, x12, y12 = parse_bounds(b1)
#         x21, y21, x22, y22 = parse_bounds(b2)

#         # 检查包含关系或相等
#         is_contained = (
#             (x11 <= x21 and y11 <= y21 and x12 >= x22 and y12 >= y22) or  # b2 在 b1 内
#             (x21 <= x11 and y21 <= y11 and x22 >= x12 and y22 >= y12) or  # b1 在 b2 内
#             (b1 == b2)  # 完全相同
#         )
#         return is_contained
#     except:
#         pass

def is_bounds_overlap_or_contained(b1, b2):
    try:
        x11, y11, x12, y12 = parse_bounds(b1)
        x21, y21, x22, y22 = parse_bounds(b2)

        # 检查包含关系或相等
        is_contained = (
            (x11 <= x21 and y11 <= y21 and x12 >= x22 and y12 >= y22) or  # b2 在 b1 内
            (x21 <= x11 and y21 <= y11 and x22 >= x12 and y22 >= y12) or  # b1 在 b2 内
            (b1 == b2)  # 完全相同
        )

        if is_contained:
            return True

        # 新增条件：检查 b1 的中心点是否在 b2 范围内
        cx1 = (x11 + x12) / 2
        cy1 = (y11 + y12) / 2
        if x21 <= cx1 <= x22 and y21 <= cy1 <= y22:
            return True

        return False
    except Exception:
        return False

# def get_component_no(text):
#     # 匹配 "### Updated_UI_No" 后一行中的中括号内容
#     # Matched_UI_No
#     match = re.search(r'### Matched_UI_No\s*\n\s*\[(.*?)\]', text)

#     if match:
#         result = match.group(1)
#         print(result)  # 输出 '13'
#     else:
#         result = ''
#         print("没有找到匹配内容")

#     return result

def get_component_no(text):
    # 优先匹配 "### Matched_UI_No" 后一行中的中括号内容
    match = re.search(r'### Matched_UI_No\s*\n\s*\[(.*?)\]', text)

    if match:
        result = match.group(1)
        print(result)
        return result
    else:
        # fallback：找最后一个 [] 内的内容
        matches = re.findall(r'\[(.*?)\]', text)
        if matches:
            result = matches[-1]  # 取最后一个
            print(result)
            return result

    print("没有找到匹配内容")
    return ''

def extract_all_child_components(all_gui_components_dict):
    """
    提取每条路径的最底层子组件（没有其他路径以它为前缀的路径）
    返回值是一个新的 dict，只包含叶子节点组件
    """
    all_paths = list(all_gui_components_dict.keys())
    leaf_components = {}

    for path in all_paths:
        is_leaf = True
        for other_path in all_paths:
            if other_path != path and other_path.startswith(path + "/"):
                is_leaf = False
                break
        if is_leaf:
            leaf_components[path] = all_gui_components_dict[path]
    
    return leaf_components

# def parse_bounds(bounds_str):
#     """
#     解析bounds字符串，例如 "[0,126][1216,2688]" -> ((0, 126), (1216, 2688))
#     返回 (left, top, right, bottom)
#     """
#     import re
#     matches = re.findall(r'\[(\d+),(\d+)\]', bounds_str)
#     if len(matches) == 2:
#         x1, y1 = int(matches[0][0]), int(matches[0][1])
#         x2, y2 = int(matches[1][0]), int(matches[1][1])
#         return (x1, y1, x2, y2)
#     return None

def rectangles_overlap(rect1, rect2):
    """
    检查两个矩形是否重叠
    rect格式: (left, top, right, bottom)
    """
    left1, top1, right1, bottom1 = rect1
    left2, top2, right2, bottom2 = rect2
    
    # 检查是否不重叠
    if (right1 <= left2 or right2 <= left1 or 
        bottom1 <= top2 or bottom2 <= top1):
        return False
    return True

def rectangle_contains(outer_rect, inner_rect):
    """
    检查outer_rect是否完全包含inner_rect
    """
    left1, top1, right1, bottom1 = outer_rect
    left2, top2, right2, bottom2 = inner_rect
    
    return (left1 <= left2 and top1 <= top2 and 
            right1 >= right2 and bottom1 >= bottom2)

def get_component_depth(xpath):
    """
    根据xpath路径计算组件的层级深度
    层级越深，z-index越高（越在上层）
    """
    return xpath.count('/')

def is_component_visible(target_xpath, target_bounds, all_components):
    """
    检查目标组件是否被其他组件完全遮挡
    """
    target_rect = parse_bounds(target_bounds)
    if not target_rect:
        return False
    
    target_depth = get_component_depth(target_xpath)
    
    for xpath, bounds in all_components.items():
        if xpath == target_xpath:
            continue
            
        other_rect = parse_bounds(bounds)
        if not other_rect:
            continue
        
        other_depth = get_component_depth(xpath)
        
        # 只考虑同级或更高层级的组件
        if other_depth >= target_depth:
            # 检查是否完全被遮挡
            if rectangle_contains(other_rect, target_rect):
                return False
    
    return True

def extract_all_visible_child_components(all_child_gui_components_dict):
    """
    提取所有可见的UI组件，过滤掉被遮挡的组件
    
    算法思路：
    1. 解析每个组件的bounds坐标
    2. 根据xpath层级和坐标位置判断组件的可见性
    3. 对于重叠的组件，保留层级更高（xpath更深）的组件
    4. 返回所有可见组件的字典
    """
    if not all_child_gui_components_dict:
        return {}
    
    visible_components = {}
    
    # 按照组件层级深度排序，深度越大越在上层
    sorted_components = sorted(
        all_child_gui_components_dict.items(),
        key=lambda x: get_component_depth(x[0]),
        reverse=True
    )
    
    for xpath, bounds in sorted_components:
        # 检查当前组件是否可见（未被完全遮挡）
        if is_component_visible(xpath, bounds, all_child_gui_components_dict):
            visible_components[xpath] = bounds
    
    return visible_components

def is_parent_child_relationship(parent_xpath, child_xpath):
    """
    检查两个xpath是否存在父子关系
    """
    return child_xpath.startswith(parent_xpath + "/")

def get_ui_layer_priority(xpath):
    """
    根据UI组件类型和位置确定层级优先级
    返回值越大，层级越高
    """
    # SheetMask 和 Sheet 相关组件优先级最高
    if "SheetMask" in xpath or "SheetWrapper" in xpath:
        return 1000 + get_component_depth(xpath)
    
    # WindowScene 相关组件（通常是状态栏、导航栏）优先级较高
    if "WindowScene" in xpath:
        return 800 + get_component_depth(xpath)
    
    # 其他组件使用标准深度
    return get_component_depth(xpath)

def extract_all_visible_child_components_advanced(all_child_gui_components_dict):
    """
    高级版本：更精确的可见性检测算法
    
    优化内容：
    1. 识别弹窗遮罩和弹窗内容
    2. 正确处理UI层级优先级
    3. 考虑父子组件关系
    4. 处理特殊UI组件（如SheetMask）
    """
    if not all_child_gui_components_dict:
        return {}
    
    # 解析所有组件的bounds和层级信息
    parsed_components = {}
    sheet_mask_exists = False
    sheet_mask_rect = None
    
    for xpath, bounds in all_child_gui_components_dict.items():
        rect = parse_bounds(bounds)
        if rect:
            parsed_components[xpath] = {
                'bounds': bounds,
                'rect': rect,
                'depth': get_component_depth(xpath),
                'priority': get_ui_layer_priority(xpath),
                'visible': True,
                'is_sheet_related': "Sheet" in xpath,
                'is_window_scene': "WindowScene" in xpath
            }
            
            # 检查是否存在SheetMask
            if "SheetMask" in xpath:
                sheet_mask_exists = True
                sheet_mask_rect = rect
    
    # 按优先级排序，优先级高的在前
    sorted_xpaths = sorted(parsed_components.keys(), 
                          key=lambda x: parsed_components[x]['priority'], 
                          reverse=True)
    
    # 如果存在SheetMask，需要特殊处理
    if sheet_mask_exists and sheet_mask_rect:
        # SheetMask会遮挡所有非Sheet相关的组件
        for xpath, component in parsed_components.items():
            if not component['is_sheet_related'] and not component['is_window_scene']:
                # 检查是否被SheetMask完全遮挡
                if rectangles_overlap(component['rect'], sheet_mask_rect):
                    component['visible'] = False
    
    # 检查组件间的遮挡关系
    for i, current_xpath in enumerate(sorted_xpaths):
        current_component = parsed_components[current_xpath]
        
        if not current_component['visible']:
            continue
            
        current_rect = current_component['rect']
        current_priority = current_component['priority']
        
        # 检查是否被其他更高优先级的组件遮挡
        for j in range(i):
            other_xpath = sorted_xpaths[j]
            other_component = parsed_components[other_xpath]
            
            if not other_component['visible']:
                continue
            
            # 跳过父子关系的组件
            if (is_parent_child_relationship(other_xpath, current_xpath) or 
                is_parent_child_relationship(current_xpath, other_xpath)):
                continue
                
            other_rect = other_component['rect']
            other_priority = other_component['priority']
            
            # 只有更高优先级的组件才能遮挡当前组件
            if other_priority > current_priority:
                # 检查是否完全被遮挡
                if rectangle_contains(other_rect, current_rect):
                    current_component['visible'] = False
                    break
                # 检查是否有显著重叠（超过80%面积）
                elif calculate_overlap_ratio(current_rect, other_rect) > 0.8:
                    current_component['visible'] = False
                    break
    
    # 返回所有可见组件
    visible_components = {}
    for xpath, component in parsed_components.items():
        if component['visible']:
            visible_components[xpath] = component['bounds']
    
    return visible_components

def calculate_overlap_ratio(rect1, rect2):
    """
    计算rect1被rect2遮挡的面积比例
    """
    left1, top1, right1, bottom1 = rect1
    left2, top2, right2, bottom2 = rect2
    
    # 计算交集
    overlap_left = max(left1, left2)
    overlap_top = max(top1, top2)
    overlap_right = min(right1, right2)
    overlap_bottom = min(bottom1, bottom2)
    
    if overlap_left >= overlap_right or overlap_top >= overlap_bottom:
        return 0.0
    
    # 计算面积
    overlap_area = (overlap_right - overlap_left) * (overlap_bottom - overlap_top)
    rect1_area = (right1 - left1) * (bottom1 - top1)
    
    if rect1_area == 0:
        return 0.0
    
    return overlap_area / rect1_area


def slice_component(image_path: str, bounds_str: str) -> Image.Image:
    """
    从图片路径和组件 bounds 字符串中裁剪出对应的子图像
    bounds_str 格式示例: "[247,1136][1073,1197]"
    """
    # 解析 bounds
    match = re.findall(r"\[(\d+),(\d+)\]", bounds_str)
    if not match or len(match) != 2:
        raise ValueError(f"Bounds 格式错误: {bounds_str}")

    (x1, y1), (x2, y2) = [(int(x), int(y)) for x, y in match]

    # 打开图片
    image = Image.open(image_path)

    # 裁剪图像 (注意 box=(left, upper, right, lower))
    component_img = image.crop((x1, y1, x2, y2))

    return component_img

def natural_sort_key(s):
    """支持 test0, test1, test10 这种自然排序"""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]

def gui_match_llm_reasoning():

    patch_dict = {}
    # patch_candidates_dict = read_json(args.patch_dir)

    # task_instances = os.listdir(args.task_dir)
    task_instances = sorted(os.listdir(args.task_dir), key=natural_sort_key)
    
    success_fixes = 0
    pre_success_fixes = 0
    val_success_fixes = 0

    # load qwen model
    if 'Qwen' in args.base_model:
        if '7B' in args.base_model or '3B' in args.base_model:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.base_model, torch_dtype="auto", device_map="auto"
            )
        else:
            # 量化配置：启用 8bit 加载
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,
                llm_int8_skip_modules=None,
                llm_int8_enable_fp32_cpu_offload=False  # 如果内存不够，可以设为 True
            )

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.base_model,
                quantization_config=bnb_config,
                device_map="auto",  # 注意：8bit 只能配合 auto 或具体 device map
            )

            # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            #     args.base_model,
            #     torch_dtype=torch.bfloat16,
            #     attn_implementation="flash_attention_2",
            #     # device_map="auto",
            #     device_map={"": "cuda:0"},    # ✅ 强制全放进 GPU
            #     max_memory={0: "46GiB"},      # ✅ 明确最大显存占用
            # )

        min_pixels = 720 * 28 * 28
        max_pixels = 1920 * 28 * 28

        processor = AutoProcessor.from_pretrained(
            args.base_model, min_pixels=min_pixels, max_pixels=max_pixels
        )
        # processor = AutoProcessor.from_pretrained(args.base_model)

    for instance_no, instance in enumerate(task_instances):
        # if instance == 'test225':
        #     break
        # else:
        #     continue
        
        print(f'{instance_no+1}/{len(task_instances)} - {instance}')
        logger.info(f'{instance_no+1}/{len(task_instances)} - {instance}')

        instance_path = os.path.join(args.task_dir, instance)
        # print(instance_path)
        logger.info(f'{instance_path}')

        ori_file_lists = [file_name for file_name in os.listdir(instance_path) if 'original.' in file_name and 'highlight' not in file_name]
        ori_screenshot_file_name = [file_name for file_name in ori_file_lists if '.png' in file_name or '.jpeg' in file_name]
        ori_screenshot_path = os.path.join(instance_path, ori_screenshot_file_name[0])
        ori_xml_file_path = os.path.join(instance_path, "original.json")
        ori_xpath_file_path = os.path.join(instance_path, "original.txt")

        
        tgt_file_path = os.path.join(instance_path, "result.txt")
        if os.path.exists(tgt_file_path):
            pass
        else:
            tgt_file_path = os.path.join(instance_path, "target.txt")
        

        update_screenshot_lists = sorted([file_name for file_name in os.listdir(instance_path) if '.jpeg' in file_name and 'highlight' not in file_name and 'original' not in file_name])
        update_screenshot_path = os.path.join(instance_path, update_screenshot_lists[0])
        update_xml_file_path = os.path.join(instance_path, update_screenshot_lists[0].replace('.jpeg', '.json'))


        if args.reranking != 'OPEN':
            logger.info('No Ranking')
            ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
            tgt_gui_position, tgt_image_highlight, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)

            

            # 从xml文件中解析并提取所有的ui组件的xpath及bounds，并存储到一个dict返回
            all_gui_components_dict = extract_all_gui_components_from_json(update_xml_file_path)
            all_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_components.json')
            save_json_file(all_gui_components_dict_file_path, all_gui_components_dict)

            # 从所有UI 组件中提取所有子组件，即每个路径最深层次的组件，存储到all_child_gui_components_dict
            all_child_gui_components_dict = extract_all_child_components(all_gui_components_dict)
            all_child_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_child_components.json')
            save_json_file(all_child_gui_components_dict_file_path, all_child_gui_components_dict)

            # 根据所有组件的Xpath路径和bounds范围，仅仅提取UI界面最上层的可以直接显示的组件，例如新的弹窗中的组件。对于被覆盖掉的下层看不到的组件，则直接过滤掉。最后，将所有可以在页面直接看到的组件进行存储到dict
            all_visible_child_gui_components_dict = extract_all_visible_child_components(all_child_gui_components_dict)
            # all_visible_child_gui_components_dict = extract_all_visible_child_components_advanced(all_child_gui_components_dict)
            all_visible_child_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_visible_child_components.json')
            save_json_file(all_visible_child_gui_components_dict_file_path, all_visible_child_gui_components_dict)

            # 将all_gui_components_dict所有组件的bounds提取出来，并合并相同的组件bounds。然后根据这些bounds在update_screenshot上用绿色方框将每个组件的位置绘制出来，并给每个组件标记上唯一的序号。最后，将标记过的update_screenshot图像存储到本地，返回标记过的update_screenshot图像和该图像的文件路径。
            marked_update_screenshot, marked_update_screenshot_path, marked_components_dict = mark_all_components_bounds_in_screenshot_alpha_inoutside(all_child_gui_components_dict, update_screenshot_path, bg_color=(0,128,0), bg_alpha=120)
            # marked_update_screenshot, marked_update_screenshot_path = mark_all_components_bounds_in_screenshot(update_screenshot_path)
            logger.info(f'标记所有组件的IMAGE文件: {marked_update_screenshot_path}')
            marked_image_component_list = get_bug_scenarion_images(marked_update_screenshot_path, args)
        
        
        elif args.reranking == 'OPEN':
            logger.info('Ranking')
            # tgt_gui_position, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)
            tgt_gui_position, tgt_image_highlight, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)
            tgt_gui_position_parse = parse_bounds(tgt_gui_position)
            tgt_gui_bounds_list = list(tgt_gui_position_parse)
            tgt_gui_bounds = f'[{tgt_gui_bounds_list[0]},{tgt_gui_bounds_list[1]}][{tgt_gui_bounds_list[2]},{tgt_gui_bounds_list[3]}]'

            ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
            # ori_gui_position = parse_bounds(ori_gui_position)
            ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_image_component, ori_image_component_path, ori_gui_xpath = ori_ui_extract(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
            ori_gui_bounds_list = list(ori_gui_position)
            ori_gui_bounds = f'[{ori_gui_bounds_list[0]},{ori_gui_bounds_list[1]}][{ori_gui_bounds_list[2]},{ori_gui_bounds_list[3]}]'
            logger.info(f'原始UI组件的Bounds:{ori_gui_bounds}')
            logger.info(f'原始UI组件的XPath:{ori_gui_xpath}')
            # logger.info(f'原始标记UI组件的图像文件路径:{ori_image_highlight_path}')
            # logger.info(f'原始提取UI组件的图像文件路径:{ori_image_component_path}')

            logger.info(f'目标UI组件的Bounds:{tgt_gui_bounds}')
            logger.info(f'目标UI组件的XPath:{tgt_gui_xpath}')


            # 从xml文件中解析并提取所有的ui组件的xpath及bounds，并存储到一个dict返回
            all_gui_components_dict = extract_all_gui_components_from_json(update_xml_file_path)
            all_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_components.json')
            save_json_file(all_gui_components_dict_file_path, all_gui_components_dict)


            # 从所有UI 组件中提取所有子组件，即每个路径最深层次的组件，存储到all_child_gui_components_dict
            all_child_gui_components_dict = extract_all_child_components(all_gui_components_dict)
            all_child_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_child_components.json')
            save_json_file(all_child_gui_components_dict_file_path, all_child_gui_components_dict)

            

            # 从all_gui_components_dict中筛选出与原始UI组件的Bounds:{ori_gui_position}大小形状相近的组件，并存储到selected_size_gui_components_dict中
            selected_size_gui_components_dict = selected_size_gui_components(ori_gui_position, all_child_gui_components_dict, args.tolerance)
            # selected_size_gui_components_dict = all_gui_components_dict
            selected_size_gui_components_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components.json')
            # save_json_file(selected_size_gui_components_dict_file_path, selected_size_gui_components_dict)


            
            # 根据筛选出来的selected_size_gui_components_dict的数据，逐个遍历筛选组件的bounds并截取该组件的ui图像。update_screenshot_path是整个屏幕截图的图像文件，你需要截取到每个组件的范围图像
            components_images_dir = os.path.join(instance_path, 'components_images')
            all_selected_gui_components_images_dict = extract_selected_components_bounds_images(selected_size_gui_components_dict, update_screenshot_path, components_images_dir)
            all_selected_gui_components_images_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components_images.json')
            # save_json_file(all_selected_gui_components_images_dict_file_path, all_selected_gui_components_images_dict)


            # 遍历all_selected_gui_components_images_dict中每个组件图像，并将每个组件图像与原始组件图像ori_image_highlight_path进行相似度比对
            # 计算两个组件的相似度，并根据相似度对所有all_selected_gui_components_images_dict中的组件进行排序
            components_similarity_dict = rank_all_componets(all_selected_gui_components_images_dict, ori_image_component_path, ori_gui_xpath, ori_gui_bounds, args.alpha, args.beta)
            # 按 final_score 降序排序
            sorted_components_similarity_dict = dict(
                sorted(
                    components_similarity_dict.items(),
                    key=lambda item: item[1]['final_score'],
                    reverse=True
                )
            )
            components_similarity_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components_images_similarity.json')
            save_json_file(components_similarity_dict_file_path, sorted_components_similarity_dict)

            
            # 只筛选top-n的元素进行视觉分析，减少搜索空间
            bounds_dict = {k: v["component_bounds"] for k, v in list(components_similarity_dict.items())[:args.top_n]}



            # 将all_gui_components_dict所有组件的bounds提取出来，并合并相同的组件bounds。然后根据这些bounds在update_screenshot上用绿色方框将每个组件的位置绘制出来，并给每个组件标记上唯一的序号。最后，将标记过的update_screenshot图像存储到本地，返回标记过的update_screenshot图像和该图像的文件路径。
            marked_update_screenshot, marked_update_screenshot_path, marked_components_dict = mark_all_components_bounds_in_screenshot_alpha_inoutside(bounds_dict, update_screenshot_path, bg_color=(0,128,0), bg_alpha=120)
            # marked_update_screenshot, marked_update_screenshot_path = mark_all_components_bounds_in_screenshot(update_screenshot_path)
            logger.info(f'标记Reranking组件的IMAGE文件: {marked_update_screenshot_path}')
            marked_image_component_list = get_bug_scenarion_images(marked_update_screenshot_path, args)


            




        # continue
        logger.info(ori_image_component_path)
        logger.info(ori_image_highlight_path)
        ori_image_highlight_list = get_bug_scenarion_images(ori_image_highlight_path, args)
        ori_image_component_list = get_bug_scenarion_images(ori_image_component_path, args)
        

        val_ui_bounds = ''
        val_ui_path = ''

        val_result_dict = {}
        val_result_dict_file_path = os.path.join(instance_path, args.output_dir, "val_result_dict.json")

        # if os.path.isfile(val_result_dict_file_path):

        #     val_result_dict = read_json(val_result_dict_file_path)
        #     val_patch_no_list = [no for no in val_result_dict.keys()]
        #     patch_no = val_patch_no_list[-1]

        #     pre_gui_position = val_result_dict[patch_no]['pre_gui_position']
        #     pre_gui_xpath = val_result_dict[patch_no]['pre_gui_xpath']
        #     tgt_gui_position = val_result_dict[patch_no]['tgt_gui_bounds']
        #     tgt_gui_xpath = val_result_dict[patch_no]['tgt_gui_xpath'] 

        #     val_ui_bounds = val_result_dict[patch_no]['val_gui_bounds']
        #     val_ui_path = val_result_dict[patch_no]['val_gui_xpath']

        #     analyze_result = val_result_dict[patch_no]['llm_analyze']
        #     token_usage = val_result_dict[patch_no]['llm_token']

            # logger.info(f'Val Result:\n {analyze_result}')

        if instance:

            system_prompt, user_prompt = component_match_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, ori_image_component_list, marked_image_component_list)

            analyze_result = ''
            token_usage = ''
            pre_component_bounds = ''
            pre_component_no = ''
            

            
            # start rule match
            # all_gui_components_dict
            rule_match_result = ''
            tmp_images_list = []
            tmp_similarity = 0
            logger.info('Start match ...')
            for component_no, key in enumerate(all_gui_components_dict):

                update_component_xpath = key
                update_component_xpath_clean = re.sub(r'^(?:/root)+', '/root', key)
                update_component_bounds = all_gui_components_dict[key]

                # 如果xpath一致
                if ori_gui_xpath == update_component_xpath or ori_gui_xpath == update_component_xpath_clean:
                    if ori_gui_bounds == update_component_bounds: 
                        rule_match_result = 'SUCCESS'
                        logger.info(f'Rule XPath+Bounds have Match {component_no}')
                        pre_component_xpath = update_component_xpath
                        pre_component_bounds = update_component_bounds
                        logger.info(f'{pre_component_bounds}')
                        pre_component_no = 'RULE MATCH SUCCESS'
                        break
                    else:
                        try:
                            update_image_component = slice_component(update_screenshot_path, update_component_bounds)
                            image_similarity = compute_ssim(ori_image_component, update_image_component)
                            if image_similarity > 0.9:
                                rule_match_result = 'SUCCESS'
                                logger.info(f'Rule XPath+Image have Match {component_no}')
                                pre_component_xpath = update_component_xpath
                                pre_component_bounds = update_component_bounds
                                logger.info(f'{pre_component_bounds}')
                                pre_component_no = 'RULE MATCH SUCCESS'
                                break
                        except:
                            continue
                else:
                    if ori_gui_bounds == update_component_bounds: 
                        try:
                            update_image_component = slice_component(update_screenshot_path, update_component_bounds)
                            image_similarity = compute_ssim(ori_image_component, update_image_component)
                            if image_similarity > 0.9:
                                rule_match_result = 'SUCCESS'
                                logger.info(f'Rule Bounds+Image have Match {component_no}')
                                pre_component_xpath = update_component_xpath
                                pre_component_bounds = update_component_bounds
                                logger.info(f'{pre_component_bounds}')
                                pre_component_no = 'RULE MATCH SUCCESS'
                                break
                        except:
                            continue
                    else:
                        try:
                            update_image_component = slice_component(update_screenshot_path, update_component_bounds)
                            image_similarity = compute_ssim(ori_image_component, update_image_component)
                            if image_similarity > 0.94:
                                # rule_match_result = 'SUCCESS'
                                # logger.info(f'Rule Image have Match {component_no}')
                                # pre_component_xpath = update_component_xpath
                                # pre_component_bounds = update_component_bounds
                                # logger.info(f'{pre_component_bounds}')
                                # pre_component_no = 'RULE MATCH SUCCESS'
                                if image_similarity > tmp_similarity:
                                    tmp_similarity = image_similarity
                                    logger.info(f'{component_no}, {update_component_xpath}, {image_similarity}')
                                    tmp_images_list.append([component_no, update_component_xpath, update_component_bounds])
                        except:
                            continue

            if rule_match_result != 'SUCCESS' and len(tmp_images_list) >= 1:
                rule_match_result = 'SUCCESS'
                logger.info(f'Rule Image have Match {tmp_images_list[-1][0]}')
                pre_component_xpath = tmp_images_list[-1][1]
                pre_component_bounds = tmp_images_list[-1][2]
                logger.info(f'{pre_component_bounds}')
                pre_component_no = 'RULE MATCH SUCCESS'





            # start LLM reasoning
            if rule_match_result != 'SUCCESS':
                logger.info('Match fail, start LLM reasoning...')
            # if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'Qwen' in args.base_model or 'qwen' in args.base_model:
                
                result_dir = os.path.join(instance_path, args.output_dir)
                os.makedirs(result_dir, exist_ok=True)
                max_tries = 4

                if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                    for i in range(0, max_tries):
                        logger.info(f'Request Time: {i+1}')
                        try:
                            analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
                            pre_component_no = get_component_no(analyze_result)
                            if ',' in pre_component_no:
                                pre_component_no = pre_component_no.split(',')[0].strip()
                            pre_component_bounds = marked_components_dict[pre_component_no]['bounds']
                            pre_component_xpath = marked_components_dict[pre_component_no]['xpath']

                            

                            if pre_component_no != '':
                                break
                            else:
                                logger.info(f'Fail Response:\n {analyze_result}')
                                logger.info(f'Try Again')
                        except Exception as e:
                            logger.info(f'Error: {e}')

                if 'Qwen' in args.base_model or 'qwen' in args.base_model:
                    
                    for i in range(0, max_tries):
                        logger.info(f'Request Time: {i+1}')
                        try:
                            if 'Qwen' in args.base_model:
                                analyze_result, token_usage = qwen_chat(system_prompt, user_prompt, args, model, processor)
                            elif 'qwen' in args.base_model:
                                analyze_result, token_usage = aliyun_chat(system_prompt, user_prompt, args, 0.0, 1)
                            pre_component_no = get_component_no(analyze_result)
                            if ',' in pre_component_no:
                                pre_component_no = pre_component_no.split(',')[0].strip()
                            pre_component_bounds = marked_components_dict[pre_component_no]['bounds']
                            pre_component_xpath = marked_components_dict[pre_component_no]['xpath']

                            if pre_component_no != '':
                                break
                            else:
                                logger.info(f'Fail Response:\n {analyze_result}')
                                logger.info(f'Try Again')
                        except Exception as e:
                            logger.info(f'Error: {e}')

                
            tgt_component_bounds = tgt_gui_position

            if pre_component_bounds == '':  # 如果模型失败返回有效值，则直接取reranking的第一个组件作为预测组件
                logger.info('Select the 1st element...')
                # 取第一个 key
                first_key = next(iter(sorted_components_similarity_dict))
                # 取该 key 下的 "component_bounds"
                pre_component_bounds = sorted_components_similarity_dict[first_key]["component_bounds"]
                pre_component_xpath = first_key


            logger.info(f'Pre Result:\n {analyze_result}')
            logger.info(f'Pre Xpath = {pre_component_xpath}')
            logger.info(f'Pre Bounds = {pre_component_bounds}')
            logger.info(f'Tgt Bounds = {tgt_component_bounds}')

            val_result_dict['component_no'] = pre_component_no
            val_result_dict['bounds'] = pre_component_bounds
            val_result_dict['xpath'] = pre_component_xpath

            save_json_file(val_result_dict_file_path, val_result_dict)

            if pre_component_bounds: # 高亮绘制预测到的组件位置图片，为开发人员提供参考
                pre_gui_position, pre_image_highlight, pre_gui_xpath = mark_pre_ui_position(update_screenshot_path, update_xml_file_path, pre_component_bounds)
            

            # 如果预测组件bounds范围（pre_component_bound）在目标组件范围之内，或目标组件范围在预测组件范围之内，或两个组件范围相同。满足任意一个条件，则返回匹配成功
            if pre_component_bounds == tgt_component_bounds:
                logger.info("Bounds match successfully. ==")
                success_fixes += 1
            elif is_bounds_overlap_or_contained(pre_component_bounds, tgt_component_bounds):
                logger.info("Bounds match successfully. > or <")
                success_fixes += 1
            else:
                logger.info("Unsuccessfully")



            print(analyze_result)


    logger.info(f"Resolved/All={success_fixes}/{len(task_instances)}, ACC={success_fixes/len(task_instances)*100}%")


def gui_found_page_match_llm_reasoning():

    patch_dict = {}
    # patch_candidates_dict = read_json(args.patch_dir)

    # task_instances = os.listdir(args.task_dir)
    task_instances = sorted(os.listdir(args.task_dir), key=natural_sort_key)
    
    success_fixes = 0
    pre_success_fixes = 0
    val_success_fixes = 0


    for instance_no, instance in enumerate(task_instances):
        # if instance == 'test225':
        #     break
        # else:
        #     continue
        
        print(f'{instance_no+1}/{len(task_instances)} - {instance}')
        logger.info(f'{instance_no+1}/{len(task_instances)} - {instance}')

        instance_path = os.path.join(args.task_dir, instance)
        # print(instance_path)
        logger.info(f'{instance_path}')

        ori_file_lists = [file_name for file_name in os.listdir(instance_path) if 'original.' in file_name and 'highlight' not in file_name]
        ori_screenshot_file_name = [file_name for file_name in ori_file_lists if '.png' in file_name or '.jpeg' in file_name]
        ori_screenshot_path = os.path.join(instance_path, ori_screenshot_file_name[0])
        ori_xml_file_path = os.path.join(instance_path, "original.json")
        ori_xpath_file_path = os.path.join(instance_path, "original.txt")

        
        tgt_file_path = os.path.join(instance_path, "result.txt")
        if os.path.exists(tgt_file_path):
            pass
        else:
            tgt_file_path = os.path.join(instance_path, "target.txt")
        

        update_screenshot_lists = sorted([file_name for file_name in os.listdir(instance_path) if '.jpeg' in file_name and 'highlight' not in file_name and 'original' not in file_name])
        update_screenshot_path = os.path.join(instance_path, update_screenshot_lists[0])
        update_xml_file_path = os.path.join(instance_path, update_screenshot_lists[0].replace('.jpeg', '.json'))


        if args.reranking != 'OPEN':
            logger.info('No Ranking')
            ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
            tgt_gui_position, tgt_image_highlight, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)

            

            # 从xml文件中解析并提取所有的ui组件的xpath及bounds，并存储到一个dict返回
            all_gui_components_dict = extract_all_gui_components_from_json(update_xml_file_path)
            all_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_components.json')
            save_json_file(all_gui_components_dict_file_path, all_gui_components_dict)

            # 从所有UI 组件中提取所有子组件，即每个路径最深层次的组件，存储到all_child_gui_components_dict
            all_child_gui_components_dict = extract_all_child_components(all_gui_components_dict)
            all_child_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_child_components.json')
            save_json_file(all_child_gui_components_dict_file_path, all_child_gui_components_dict)

            # 根据所有组件的Xpath路径和bounds范围，仅仅提取UI界面最上层的可以直接显示的组件，例如新的弹窗中的组件。对于被覆盖掉的下层看不到的组件，则直接过滤掉。最后，将所有可以在页面直接看到的组件进行存储到dict
            all_visible_child_gui_components_dict = extract_all_visible_child_components(all_child_gui_components_dict)
            # all_visible_child_gui_components_dict = extract_all_visible_child_components_advanced(all_child_gui_components_dict)
            all_visible_child_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_visible_child_components.json')
            save_json_file(all_visible_child_gui_components_dict_file_path, all_visible_child_gui_components_dict)

            # 将all_gui_components_dict所有组件的bounds提取出来，并合并相同的组件bounds。然后根据这些bounds在update_screenshot上用绿色方框将每个组件的位置绘制出来，并给每个组件标记上唯一的序号。最后，将标记过的update_screenshot图像存储到本地，返回标记过的update_screenshot图像和该图像的文件路径。
            marked_update_screenshot, marked_update_screenshot_path, marked_components_dict = mark_all_components_bounds_in_screenshot_alpha_inoutside(all_child_gui_components_dict, update_screenshot_path, bg_color=(0,128,0), bg_alpha=120)
            # marked_update_screenshot, marked_update_screenshot_path = mark_all_components_bounds_in_screenshot(update_screenshot_path)
            logger.info(f'标记所有组件的IMAGE文件: {marked_update_screenshot_path}')
            marked_image_component_list = get_bug_scenarion_images(marked_update_screenshot_path, args)
        
        
        elif args.reranking == 'OPEN':
            logger.info('Ranking')
            # tgt_gui_position, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)
            if read_txt(tgt_file_path) == '':
                tgt_gui_position = '[0,0][0,0]'
                tgt_gui_xpath = ''
            else:
                tgt_gui_position, tgt_image_highlight, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)
            tgt_gui_position_parse = parse_bounds(tgt_gui_position)
            tgt_gui_bounds_list = list(tgt_gui_position_parse)
            tgt_gui_bounds = f'[{tgt_gui_bounds_list[0]},{tgt_gui_bounds_list[1]}][{tgt_gui_bounds_list[2]},{tgt_gui_bounds_list[3]}]'

            ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
            # ori_gui_position = parse_bounds(ori_gui_position)
            ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_image_component, ori_image_component_path, ori_gui_xpath = ori_ui_extract(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
            ori_gui_bounds_list = list(ori_gui_position)
            ori_gui_bounds = f'[{ori_gui_bounds_list[0]},{ori_gui_bounds_list[1]}][{ori_gui_bounds_list[2]},{ori_gui_bounds_list[3]}]'
            logger.info(f'原始UI组件的Bounds:{ori_gui_bounds}')
            logger.info(f'原始UI组件的XPath:{ori_gui_xpath}')
            # logger.info(f'原始标记UI组件的图像文件路径:{ori_image_highlight_path}')
            # logger.info(f'原始提取UI组件的图像文件路径:{ori_image_component_path}')

            logger.info(f'目标UI组件的Bounds:{tgt_gui_bounds}')
            logger.info(f'目标UI组件的XPath:{tgt_gui_xpath}')


            # 从xml文件中解析并提取所有的ui组件的xpath及bounds，并存储到一个dict返回
            all_gui_components_dict = extract_all_gui_components_from_json(update_xml_file_path)
            all_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_components.json')
            save_json_file(all_gui_components_dict_file_path, all_gui_components_dict)


            # 从所有UI 组件中提取所有子组件，即每个路径最深层次的组件，存储到all_child_gui_components_dict
            all_child_gui_components_dict = extract_all_child_components(all_gui_components_dict)
            all_child_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_child_components.json')
            save_json_file(all_child_gui_components_dict_file_path, all_child_gui_components_dict)

            

            # 从all_gui_components_dict中筛选出与原始UI组件的Bounds:{ori_gui_position}大小形状相近的组件，并存储到selected_size_gui_components_dict中
            selected_size_gui_components_dict = selected_size_gui_components(ori_gui_position, all_child_gui_components_dict, args.tolerance)
            # selected_size_gui_components_dict = all_gui_components_dict
            selected_size_gui_components_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components.json')
            # save_json_file(selected_size_gui_components_dict_file_path, selected_size_gui_components_dict)


            
            # 根据筛选出来的selected_size_gui_components_dict的数据，逐个遍历筛选组件的bounds并截取该组件的ui图像。update_screenshot_path是整个屏幕截图的图像文件，你需要截取到每个组件的范围图像
            components_images_dir = os.path.join(instance_path, 'components_images')
            all_selected_gui_components_images_dict = extract_selected_components_bounds_images(selected_size_gui_components_dict, update_screenshot_path, components_images_dir)
            all_selected_gui_components_images_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components_images.json')
            # save_json_file(all_selected_gui_components_images_dict_file_path, all_selected_gui_components_images_dict)


            # 遍历all_selected_gui_components_images_dict中每个组件图像，并将每个组件图像与原始组件图像ori_image_highlight_path进行相似度比对
            # 计算两个组件的相似度，并根据相似度对所有all_selected_gui_components_images_dict中的组件进行排序
            components_similarity_dict = rank_all_componets(all_selected_gui_components_images_dict, ori_image_component_path, ori_gui_xpath, ori_gui_bounds, args.alpha, args.beta)
            # 按 final_score 降序排序
            sorted_components_similarity_dict = dict(
                sorted(
                    components_similarity_dict.items(),
                    key=lambda item: item[1]['final_score'],
                    reverse=True
                )
            )
            components_similarity_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components_images_similarity.json')
            save_json_file(components_similarity_dict_file_path, sorted_components_similarity_dict)

            
            # 只筛选top-n的元素进行视觉分析，减少搜索空间
            bounds_dict = {k: v["component_bounds"] for k, v in list(components_similarity_dict.items())[:args.top_n]}



            # 将all_gui_components_dict所有组件的bounds提取出来，并合并相同的组件bounds。然后根据这些bounds在update_screenshot上用绿色方框将每个组件的位置绘制出来，并给每个组件标记上唯一的序号。最后，将标记过的update_screenshot图像存储到本地，返回标记过的update_screenshot图像和该图像的文件路径。
            marked_update_screenshot, marked_update_screenshot_path, marked_components_dict = mark_all_components_bounds_in_screenshot_alpha_inoutside(bounds_dict, update_screenshot_path, bg_color=(0,128,0), bg_alpha=120)
            # marked_update_screenshot, marked_update_screenshot_path = mark_all_components_bounds_in_screenshot(update_screenshot_path)
            logger.info(f'标记Reranking组件的IMAGE文件: {marked_update_screenshot_path}')
            marked_image_component_list = get_bug_scenarion_images(marked_update_screenshot_path, args)


            




        
        logger.info(ori_image_component_path)
        logger.info(ori_image_highlight_path)
        ori_image_highlight_list = get_bug_scenarion_images(ori_image_highlight_path, args)
        ori_image_component_list = get_bug_scenarion_images(ori_image_component_path, args)

        update_image_list = get_bug_scenarion_images(update_screenshot_path, args)

        # continue
        

        val_ui_bounds = ''
        val_ui_path = ''

        val_result_dict = {}
        val_result_dict_file_path = os.path.join(instance_path, args.output_dir, "val_result_dict.json")



        # if os.path.isfile(val_result_dict_file_path):

        #     val_result_dict = read_json(val_result_dict_file_path)
        #     val_patch_no_list = [no for no in val_result_dict.keys()]
        #     patch_no = val_patch_no_list[-1]

        #     pre_gui_position = val_result_dict[patch_no]['pre_gui_position']
        #     pre_gui_xpath = val_result_dict[patch_no]['pre_gui_xpath']
        #     tgt_gui_position = val_result_dict[patch_no]['tgt_gui_bounds']
        #     tgt_gui_xpath = val_result_dict[patch_no]['tgt_gui_xpath'] 

        #     val_ui_bounds = val_result_dict[patch_no]['val_gui_bounds']
        #     val_ui_path = val_result_dict[patch_no]['val_gui_xpath']

        #     analyze_result = val_result_dict[patch_no]['llm_analyze']
        #     token_usage = val_result_dict[patch_no]['llm_token']

            # logger.info(f'Val Result:\n {analyze_result}')

        if instance:

            

            analyze_result = ''
            token_usage = ''
            pre_component_bounds = ''
            pre_component_no = ''





            # start rule match
            # all_gui_components_dict
            
            rule_match_result = ''
            tmp_images_list = []
            tmp_similarity = 0
            
            # if page_find_result == 'SUCCESS':
            if rule_match_result == '':
                logger.info('Start match ...')
                for component_no, key in enumerate(all_gui_components_dict):

                    update_component_xpath = key
                    update_component_xpath_clean = re.sub(r'^(?:/root)+', '/root', key)
                    update_component_bounds = all_gui_components_dict[key]

                    # 如果xpath一致
                    if ori_gui_xpath == update_component_xpath or ori_gui_xpath == update_component_xpath_clean:
                        if ori_gui_bounds == update_component_bounds: 
                            rule_match_result = 'SUCCESS'
                            logger.info(f'Rule XPath+Bounds have Match {component_no}')
                            pre_component_xpath = update_component_xpath
                            pre_component_bounds = update_component_bounds
                            logger.info(f'{pre_component_bounds}')
                            pre_component_no = 'RULE MATCH SUCCESS'
                            break
                        else:
                            try:
                                update_image_component = slice_component(update_screenshot_path, update_component_bounds)
                                image_similarity = compute_ssim(ori_image_component, update_image_component)
                                if image_similarity > 0.9:
                                    rule_match_result = 'SUCCESS'
                                    logger.info(f'Rule XPath+Image have Match {component_no}')
                                    pre_component_xpath = update_component_xpath
                                    pre_component_bounds = update_component_bounds
                                    logger.info(f'{pre_component_bounds}')
                                    pre_component_no = 'RULE MATCH SUCCESS'
                                    break
                            except:
                                continue
                    else:
                        if ori_gui_bounds == update_component_bounds: 
                            try:
                                update_image_component = slice_component(update_screenshot_path, update_component_bounds)
                                image_similarity = compute_ssim(ori_image_component, update_image_component)
                                if image_similarity > 0.9:
                                    rule_match_result = 'SUCCESS'
                                    logger.info(f'Rule Bounds+Image have Match {component_no}')
                                    pre_component_xpath = update_component_xpath
                                    pre_component_bounds = update_component_bounds
                                    logger.info(f'{pre_component_bounds}')
                                    pre_component_no = 'RULE MATCH SUCCESS'
                                    break
                            except:
                                continue
                        else:
                            try:
                                update_image_component = slice_component(update_screenshot_path, update_component_bounds)
                                image_similarity = compute_ssim(ori_image_component, update_image_component)
                                if image_similarity > 0.94:
                                    # rule_match_result = 'SUCCESS'
                                    # logger.info(f'Rule Image have Match {component_no}')
                                    # pre_component_xpath = update_component_xpath
                                    # pre_component_bounds = update_component_bounds
                                    # logger.info(f'{pre_component_bounds}')
                                    # pre_component_no = 'RULE MATCH SUCCESS'
                                    if image_similarity > tmp_similarity:
                                        tmp_similarity = image_similarity
                                        logger.info(f'{component_no}, {update_component_xpath}, {image_similarity}')
                                        tmp_images_list.append([component_no, update_component_xpath, update_component_bounds])
                            except:
                                continue

                if rule_match_result != 'SUCCESS' and len(tmp_images_list) >= 1:
                    rule_match_result = 'SUCCESS'
                    logger.info(f'Rule Image have Match {tmp_images_list[-1][0]}')
                    pre_component_xpath = tmp_images_list[-1][1]
                    pre_component_bounds = tmp_images_list[-1][2]
                    logger.info(f'{pre_component_bounds}')
                    pre_component_no = 'RULE MATCH SUCCESS'





            # start page found
            # check if two pages are should or not_should find
            page_find_result = ''
            

            if page_find_result == '' and rule_match_result != 'SUCCESS':
                logger.info('Match fail, Start find ...')
                system_prompt, user_prompt = page_found_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, ori_image_component_list, update_image_list)
                result_dir = os.path.join(instance_path, args.output_dir)
                os.makedirs(result_dir, exist_ok=True)
                max_tries = 4

                if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                    for i in range(0, max_tries):
                        logger.info(f'Request Time: {i+1}')
                        try:
                            analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
                            pre_component_no = get_component_no(analyze_result)
                            if ',' in pre_component_no:
                                pre_component_no = pre_component_no.split(',')[0].strip()
                            pre_component_bounds = marked_components_dict[pre_component_no]['bounds']
                            pre_component_xpath = marked_components_dict[pre_component_no]['xpath']

                            

                            if pre_component_no != '':
                                break
                            else:
                                logger.info(f'Fail Response:\n {analyze_result}')
                                logger.info(f'Try Again')
                        except Exception as e:
                            logger.info(f'Error: {e}')

                if 'Qwen' in args.base_model or 'qwen' in args.base_model:
                    
                    for i in range(0, max_tries):
                        logger.info(f'Request Time: {i+1}')
                        try:
                            if 'Qwen' in args.base_model:
                                # analyze_result, token_usage = qwen_chat(system_prompt, user_prompt, args, model, processor)
                                pass
                            elif 'qwen' in args.base_model:
                                analyze_result, token_usage = aliyun_chat(system_prompt, user_prompt, args, 0.0, 1)
                            logger.info(f'{analyze_result}')
                            find_result = get_find_result(analyze_result)
                            if find_result == 'YES':
                                page_find_result = 'SUCCESS'
                            else:
                                page_find_result = ''
                                pre_component_bounds = '[0,0][0,0]'
                                pre_component_xpath = ''

                            if find_result != '':
                                break
                            else:
                                logger.info(f'Try Again')
                        except Exception as e:
                            logger.info(f'Error: {e}')

                logger.info(f'Page Found Result = {find_result}')
                if page_find_result == '':
                    logger.info('Skip')
                    # continue
            





            # start LLM reasoning
            if rule_match_result != 'SUCCESS' and page_find_result == 'SUCCESS':
                logger.info('Match fail, find success, start LLM reasoning...')
            # if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'Qwen' in args.base_model or 'qwen' in args.base_model:

                system_prompt, user_prompt = component_match_prompt_construction(ori_gui_position, ori_gui_xpath, ori_image_highlight_list, ori_image_component_list, marked_image_component_list)
                
                result_dir = os.path.join(instance_path, args.output_dir)
                os.makedirs(result_dir, exist_ok=True)
                max_tries = 4

                if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                    for i in range(0, max_tries):
                        logger.info(f'Request Time: {i+1}')
                        try:
                            analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
                            pre_component_no = get_component_no(analyze_result)
                            if ',' in pre_component_no:
                                pre_component_no = pre_component_no.split(',')[0].strip()
                            pre_component_bounds = marked_components_dict[pre_component_no]['bounds']
                            pre_component_xpath = marked_components_dict[pre_component_no]['xpath']

                            

                            if pre_component_no != '':
                                break
                            else:
                                logger.info(f'Fail Response:\n {analyze_result}')
                                logger.info(f'Try Again')
                        except Exception as e:
                            logger.info(f'Error: {e}')

                if 'Qwen' in args.base_model or 'qwen' in args.base_model:
                    
                    for i in range(0, max_tries):
                        logger.info(f'Request Time: {i+1}')
                        try:
                            if 'Qwen' in args.base_model:
                                # analyze_result, token_usage = qwen_chat(system_prompt, user_prompt, args, model, processor)
                                pass
                            elif 'qwen' in args.base_model:
                                analyze_result, token_usage = aliyun_chat(system_prompt, user_prompt, args, 0.0, 1)
                            pre_component_no = get_component_no(analyze_result)
                            if ',' in pre_component_no:
                                pre_component_no = pre_component_no.split(',')[0].strip()
                            pre_component_bounds = marked_components_dict[pre_component_no]['bounds']
                            pre_component_xpath = marked_components_dict[pre_component_no]['xpath']

                            if pre_component_no != '':
                                break
                            else:
                                logger.info(f'Fail Response:\n {analyze_result}')
                                logger.info(f'Try Again')
                        except Exception as e:
                            logger.info(f'Error: {e}')

                
            tgt_component_bounds = tgt_gui_position

            if pre_component_bounds == '':  # 如果模型失败返回有效值，则直接取reranking的第一个组件作为预测组件
                logger.info('Select the 1st element...')
                # 取第一个 key
                first_key = next(iter(sorted_components_similarity_dict))
                # 取该 key 下的 "component_bounds"
                pre_component_bounds = sorted_components_similarity_dict[first_key]["component_bounds"]
                pre_component_xpath = first_key


            logger.info(f'Pre Result:\n {analyze_result}')
            logger.info(f'Pre Xpath = {pre_component_xpath}')
            logger.info(f'Pre Bounds = {pre_component_bounds}')
            logger.info(f'Tgt Bounds = {tgt_component_bounds}')

            val_result_dict['component_no'] = pre_component_no
            val_result_dict['bounds'] = pre_component_bounds
            val_result_dict['xpath'] = pre_component_xpath

            save_json_file(val_result_dict_file_path, val_result_dict)

            if pre_component_bounds: # 高亮绘制预测到的组件位置图片，为开发人员提供参考
                pre_gui_position, pre_image_highlight, pre_gui_xpath = mark_pre_ui_position(update_screenshot_path, update_xml_file_path, pre_component_bounds)
            

            # 如果预测组件bounds范围（pre_component_bound）在目标组件范围之内，或目标组件范围在预测组件范围之内，或两个组件范围相同。满足任意一个条件，则返回匹配成功
            if pre_component_bounds == tgt_component_bounds:
                logger.info("Bounds match successfully. ==")
                success_fixes += 1
            elif is_bounds_overlap_or_contained(pre_component_bounds, tgt_component_bounds):
                logger.info("Bounds match successfully. > or <")
                success_fixes += 1
            else:
                logger.info("Unsuccessfully")



            print(analyze_result)


    logger.info(f"Resolved/All={success_fixes}/{len(task_instances)}, ACC={success_fixes/len(task_instances)*100}%")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="run")
    parser.add_argument("--output_dir", type=str, default="result")
    parser.add_argument("--output_file", type=str, default="outputs.jsonl")
    parser.add_argument("--approach", type=str, default="Rule+LLM_Reasoning")
    
    # parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-32B-Instruct")
    parser.add_argument("--base_model", type=str, default="qwen2.5-vl-72b-instruct")
    parser.add_argument("--qwen_api_key", type=str, default="sk-eb1bdc3c16ac42d781bc81c51195d171")  # sg
    parser.add_argument("--task_dir", type=str, default=r"0808data_72b/not_should_find")
    parser.add_argument("--patch_dir", type=str, default=r"dir")

    parser.add_argument("--reranking", type=str, default="OPEN")
    parser.add_argument("--tolerance", type=float, default=5)
    parser.add_argument("--top_n", type=int, default=100)

    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.6)
    """
    综合图像、XPath 路径和 bounds 相似度排序组件。
    alpha: 图像相似度权重
    beta: XPath 路径相似度权重
    1 - alpha - beta: bounds 相似度权重
    """

    return parser.parse_args()

if __name__ == "__main__":
    
    args = get_args()

    base_model = args.base_model
    args.output_dir = f"{args.output_dir}_{base_model.replace('/', '_')}"

    setting_patch = args.task_dir

    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        filename=f"{base_model.replace('/', '_')}_val({args.approach})_({setting_patch.split('/')[-1].replace('.json', '')}).log",
        filemode='w',  
        encoding='utf-8'  
    )

    logger = logging.getLogger(__name__)

    logger.info(args)
    
    if args.approach == 'Reranking+Reasoning':
        gui_match()
    elif args.approach == 'Rule+LLM_Reasoning':
        gui_match_llm_reasoning()
    elif args.approach == 'Found+Rule+LLM_Reasoning':
        gui_found_page_match_llm_reasoning()
    