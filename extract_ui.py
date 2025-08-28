import xml.etree.ElementTree as ET
import re, json, io, os, base64
import argparse, logging
from PIL import Image, ImageDraw
from llm_io import *
import ast, time

from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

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

First, you will obtain the original version of the UI component information, including a screenshot of the original components (figure 1), their locations, and XML paths.
Second, you will obtain the updated version of the UI component information, including a screenshot of the updated components (figure 2) and XML file details. You will need to analyze the Updated Screenshot and Updated XML File to find the locations/bounds of the updated components of updated screenshot (figure 2).
Finally, you need return the updated UI component Location (i.e., bounds), Note that the bounds must be extracted from the Updated XML File.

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
I will provide you with the updated application version's screenshot (marked with red boxes indicating the UI component in updated version),  the updated UI bounds (the position/bounds of the updated UI component in the screenshot), and the updated UI path (the path of the updated UI component in the updated xml file).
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
In the software version iteration, an UI component of the updated version may change compared to the original version. However, developers may have incorrectly marked the location of components in the new version that correspond to those in the old version.
You need to browse the original version of the UI component screenshot and the updated version of the UI component screenshot. Finally, determine whether the components in the updated version match those in the original version.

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



# def find_element_by_full_path(node, path_str):
#     """
#     按给定路径查找节点，路径类似 /A/B[1]/C。
#     返回一个字典，包括当前节点的 id、key 和 children。
#     """
#     path_segments = [seg for seg in path_str.strip("/").split("/") if seg]
#     current_node = node

#     for segment in path_segments:
#         type_name, index = parse_path_segment(segment)
#         children = current_node.get("children", [])

#         # 找出所有 type 匹配的孩子节点
#         matching_children = [
#             child for child in children
#             if child.get("attributes", {}).get("type") == type_name
#         ]

#         if index >= len(matching_children):
#             return None

#         current_node = matching_children[index]

#     # 获取 id、key 和 children
#     attributes = current_node.get("attributes", {})
#     return {
#         "id": current_node,
#         "key": current_node,
#         "children": current_node
#     }
from PIL import Image, ImageDraw, ImageFilter
def draw_image(ori_screenshot_path, x1, y1, x2, y2, padding=10, line_width=None, shadow_offset=3):
    """
    在图片上绘制突出显示的标记框
    
    Args:
        ori_screenshot_path: 原始截图路径
        x1, y1, x2, y2: 要标记的元素坐标
        padding: 标记框与元素的间距（默认10像素）
        line_width: 线条宽度（None时自适应）
        shadow_offset: 阴影偏移量（默认3像素）
    
    Returns:
        tuple: (处理后的图像对象, 保存路径)
    """
    try:
        # 打开截图
        image = Image.open(ori_screenshot_path)
        
        # 确保坐标顺序正确
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # 计算元素尺寸
        element_width = x2 - x1
        element_height = y2 - y1
        
        # 自适应线条宽度
        if line_width is None:
            # 根据元素大小和图像大小动态调整线条宽度
            image_diagonal = (image.width ** 2 + image.height ** 2) ** 0.5
            element_diagonal = (element_width ** 2 + element_height ** 2) ** 0.5
            line_width = max(2, min(8, int(element_diagonal / 50) + int(image_diagonal / 1000)))
        
        # 计算外部标记框坐标（在元素外部，加上padding）
        outer_x1 = max(0, x1 - padding)
        outer_y1 = max(0, y1 - padding)
        outer_x2 = min(image.width, x2 + padding)
        outer_y2 = min(image.height, y2 + padding)
        
        # 创建一个新的图像用于绘制阴影效果
        shadow_image = Image.new('RGBA', image.size, (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow_image)
        
        # 绘制阴影（稍微偏移的深色矩形）
        shadow_x1 = outer_x1 + shadow_offset
        shadow_y1 = outer_y1 + shadow_offset
        shadow_x2 = outer_x2 + shadow_offset
        shadow_y2 = outer_y2 + shadow_offset
        
        # 确保阴影不超出图像边界
        shadow_x2 = min(shadow_x2, image.width)
        shadow_y2 = min(shadow_y2, image.height)
        
        # 绘制阴影框
        shadow_draw.rectangle(
            [shadow_x1, shadow_y1, shadow_x2, shadow_y2], 
            outline=(0, 0, 0, 100), 
            width=line_width
        )
        
        # 对阴影进行轻微模糊处理
        shadow_image = shadow_image.filter(ImageFilter.GaussianBlur(radius=1))
        
        # 将原图转换为RGBA模式以支持透明度合成
        if image.mode != 'RGBA':
            image = image.convert('RGBA')
        
        # 合成阴影
        image = Image.alpha_composite(image, shadow_image)
        
        # 在合成后的图像上绘制主标记框
        draw = ImageDraw.Draw(image)
        
        # 绘制主红色标记框（更加鲜艳和突出）
        draw.rectangle(
            [outer_x1, outer_y1, outer_x2, outer_y2], 
            outline="red", 
            width=line_width
        )
        
        # 添加内部高亮边框（可选，增强对比度）
        if line_width >= 4:
            inner_offset = line_width // 2
            draw.rectangle(
                [outer_x1 + inner_offset, outer_y1 + inner_offset, 
                 outer_x2 - inner_offset, outer_y2 - inner_offset], 
                outline=(255, 100, 100), 
                width=1
            )
        
        # 生成保存路径
        image_path = generate_output_path(ori_screenshot_path)
        
        # 转换回RGB模式保存（如果需要）
        if image_path.lower().endswith(('.jpg', '.jpeg')):
            # JPEG不支持透明度，转换为RGB
            rgb_image = Image.new('RGB', image.size, (255, 255, 255))
            rgb_image.paste(image, mask=image.split()[-1] if image.mode == 'RGBA' else None)
            rgb_image.save(image_path, quality=95)
        else:
            image.save(image_path)
        
        return image, image_path
        
    except Exception as e:
        print(f"绘制标记框时发生错误: {e}")
        # 返回原图和原路径作为备选
        try:
            original_image = Image.open(ori_screenshot_path)
            return original_image, ori_screenshot_path
        except:
            return None, ""

def generate_output_path(original_path):
    """
    生成输出文件路径，支持更多图片格式
    """
    # 获取文件名和扩展名
    base_name, ext = os.path.splitext(original_path)
    
    # 支持的图片格式
    supported_formats = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp']
    
    if ext.lower() in supported_formats:
        return f"{base_name}_highlight{ext}"
    else:
        # 默认保存为PNG格式
        return f"{base_name}_highlight.png"

# def draw_image(ori_screenshot_path, x1, y1, x2, y2):
#     # 打开截图
#     image = Image.open(ori_screenshot_path)
#     draw = ImageDraw.Draw(image)

#     # 画红色矩形框
#     try:
#         draw.rectangle([x1, y1, x2, y2], outline="red", width=5)
#     except:
#         pass

#     # 保存或显示图像
#     image_path = ''

#     if '.png' in ori_screenshot_path:
#         image.save(ori_screenshot_path.replace('.png', '_highlight.png'))
#         image_path = ori_screenshot_path.replace('.png', '_highlight.png')
#     elif '.jpeg' in ori_screenshot_path:
#         image.save(ori_screenshot_path.replace('.jpeg', '_highlight.jpeg'))
#         image_path = ori_screenshot_path.replace('.jpeg', '_highlight.jpeg')
#     # image.show()

#     return image, image_path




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
    # 5.绘制控件位置
    image_highlight, image_path = draw_image(ori_screenshot_path, x1, y1, x2, y2)

    return parsed, image_highlight, ori_xpath_file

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
        # logger.info("未找到指定路径的控件")
        parsed = (0, 0 ,0, 0)
    # 5.绘制控件位置
    try:
        image_highlight = draw_tgt_image(ori_screenshot_path, x1, y1, x2, y2)
    except:
        pass

    return parsed, ori_xpath_file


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

# def extract_updated_ui_bounds(text):
#     # 使用正则表达式匹配 Updated_UI_Bounds 后面的坐标格式
#     match = re.search(r'### Updated_UI_Bounds\s*\n?\s*\[([\d\s,]+)\]\[([\d\s,]+)\]', text)
#     if match:
#         top_left = list(map(int, match.group(1).split(',')))
#         bottom_right = list(map(int, match.group(2).split(',')))
#         return str(top_left) + str(bottom_right)
#     else:
#         return None

def extract_updated_ui_bounds(text):
    bounds = []

    # 优先查找 ### Updated_UI_Bounds 后面的坐标
    updated_section_match = re.search(r'### Updated_UI_Bounds\s*\n?\s*\[([\d\s,]+)\]\[([\d\s,]+)\]', text)
    if updated_section_match:
        top_left = list(map(int, updated_section_match.group(1).split(',')))
        bottom_right = list(map(int, updated_section_match.group(2).split(',')))
        return str(top_left) + str(bottom_right)

    # 否则查找全文中的所有符合格式的坐标
    all_matches = re.findall(r'\[(\d+),\s*(\d+)\]\[(\d+),\s*(\d+)\]', text)
    for match in all_matches:
        top_left = [int(match[0]), int(match[1])]
        bottom_right = [int(match[2]), int(match[3])]
        bounds.append((top_left, bottom_right))

    return str(bounds[0][0] + bounds[0][1])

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
    if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'deepseek' in args.base_model or 'Qwen' in args.base_model or 'qwen' in args.base_model:
        
        result_dir = os.path.join(instance_path, args.output_dir)
        os.makedirs(result_dir, exist_ok=True)

        token_usage = {}
        analyze_result = f'Error: ### Updated_UI_Bounds\n[0,0][0,0]'
        
        if os.path.isfile(os.path.join(result_dir, 'pre_result.json')):
            pre_result_dict = read_json(os.path.join(result_dir, 'pre_result.json'))

        if os.path.isfile(os.path.join(result_dir, 'analyze_result.md')) and os.path.isfile(os.path.join(result_dir, 'pre_result.json')) and read_markdown(os.path.join(result_dir, 'analyze_result.md')) != '' and '[0,0][0,0]' not in read_markdown(os.path.join(result_dir, 'analyze_result.md')) and pre_result_dict['best_path'] != '':
            print("文件存在")
            analyze_result = read_markdown(os.path.join(result_dir, 'analyze_result.md'))
        else:
        # if instance_path:
            print("分析结果")
            if 'gpt' in args.base_model or 'o4-mini' in args.base_model:
                analyze_result, token_usage = openai_chat(system_prompt, user_prompt, args, 0.0, 1)
            if 'deepseek' in args.base_model:
                analyze_result, token_usage = deepseek_chat(system_prompt, user_prompt, args, 0.0, 1)
            if 'Qwen' in args.base_model or 'qwen' in args.base_model:
                logger.info(f'{args.base_model}')
                try:
                    if 'Qwen' in args.base_model:
                        analyze_result, token_usage = qwen_chat(system_prompt, user_prompt, args, model, processor)
                    elif 'qwen' in args.base_model:
                        analyze_result, token_usage = aliyun_chat(system_prompt, user_prompt, args, 0.0, 1)
                    logger.info(f'{analyze_result}')
                except Exception as e:
                    logger.info(f'Error: {e}')
                    analyze_result = f'Error: {e}\n ### Updated_UI_Bounds\n[0,0][0,0]'
                    token_usage = {}
                    
                    
                        
            analyze_result.replace('```result.md','').replace('```','')
            save_markdown(analyze_result, os.path.join(result_dir, 'analyze_result.md'))
            save_json_file(os.path.join(result_dir, 'token_usage.json'), token_usage)
        
        update_gui_position = analyze_result.split('### Updated_UI_Bounds')[-1].strip()
        if update_gui_position:
            pass
        else:
            update_gui_position = extract_updated_ui_bounds(analyze_result)
        print(update_gui_position)
        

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

    return update_gui_position, best_path, update_image_path, analyze_result
        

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
    if 'gpt' in args.base_model or 'o4-mini' in args.base_model or 'deepseek' in args.base_model or 'Qwen' in args.base_model or 'qwen' in args.base_model:
        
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
            if 'Qwen' in args.base_model or 'qwen' in args.base_model:
                if 'Qwen' in args.base_model:
                    analyze_result, token_usage = qwen_chat(system_prompt, user_prompt, args, model, processor)
                elif 'qwen' in args.base_model:
                    analyze_result, token_usage = aliyun_chat(system_prompt, user_prompt, args, 0.0, 1)
            analyze_result.replace('```result.md','').replace('```','')
            save_markdown(analyze_result, val_result_file_path)
            save_json_file(os.path.join(result_dir, f'token_usage_val_{val_turns}.json'), token_usage)
        
    logger.info(analyze_result)

    if 'Match Correct' in analyze_result or 'Match Successful' in analyze_result:
        return '', '', ''
    else:
        pass
    
    # update_gui_position = analyze_result.split('### Updated_UI_Bounds')[-1].strip()
    update_gui_position = extract_updated_ui_bounds(analyze_result)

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



def gui_match():

    patch_candidates_file = os.listdir(args.patch_dir)
    patch_candidates_dict = read_json(os.path.join(args.patch_dir, patch_candidates_file[0]))

    task_instances = os.listdir(args.task_dir)
    success_fixes = 0


       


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

        update_screenshot_lists = [file_name for file_name in os.listdir(instance_path) if '.jpeg' in file_name and 'highlight' not in file_name and 'original.' not in file_name]
        update_screenshot_path = os.path.join(instance_path, update_screenshot_lists[0])
        update_xml_file_path = os.path.join(instance_path, update_screenshot_lists[0].replace('.jpeg', '.json'))
        



        ori_gui_position, ori_image_highlight, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
        tgt_gui_position, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)

        match_result = ''
        pre_image_highlight_path = ''

        if os.path.isfile(pre_file_path):
            if '.png' in update_screenshot_path:
                pre_image_highlight_path = update_screenshot_path.replace('.png', '_highlight.png')
            elif '.jpeg' in update_screenshot_path:
                pre_image_highlight_path = update_screenshot_path.replace('.jpeg', '_highlight.jpeg')
            pre_gui_xpath =  read_json(pre_file_path)["best_path"]
            pre_gui_position = read_json(pre_file_path)["best_path_bounds"]
            
        # else:
        if instance:
            for i in range(0, args.max_tries):
                try:
                    logger.info(f'Pre Try Request: {i+1}')
                    pre_gui_position, pre_gui_xpath, pre_image_highlight_path, analyze_result = pre_ui_position(instance_path, ori_gui_position, ori_image_highlight, ori_gui_xpath, ori_screenshot_path, update_screenshot_path, update_xml_file_path)
                    # logger.info(f'PRE_POS: {pre_gui_position}')
                    if pre_gui_xpath != '' or 'CUDA out of memory.' in analyze_result:
                        break
                    else:
                        continue
                except Exception as e:
                    logger.info(f'Exception: {e}')
                    continue

        val_file_path = os.path.join(instance_path, args.output_dir, "val_result.json")

        
        # if os.path.isfile(val_file_path):
        #     pass
        # else:
        if instance:
            pre_image_highlight_path = pre_image_highlight_path
            for i in range(1, args.max_val_turns+1):
                print(i)
                val_turns = i
                logger.info(f'Val Try Request: {val_turns}')
                val_file_path = os.path.join(instance_path, args.output_dir, f"val_result_{val_turns}.json")
                print(f'ORI: {ori_screenshot_path}')
                print(f'PRE HIGH: {pre_image_highlight_path}')
                try: 
                    # pre_image_highlight_path, pre_gui_position, pre_gui_xpath = val_ui_position(instance_path, ori_gui_position, ori_image_highlight, ori_gui_xpath, ori_screenshot_path, update_screenshot_path, update_xml_file_path)
                    pre_image_highlight_path, pre_gui_position, pre_gui_xpath = val_ui_position(instance_path, ori_screenshot_path, ori_gui_xpath, ori_gui_position, pre_image_highlight_path, pre_gui_xpath, pre_gui_position, update_xml_file_path, update_screenshot_path, val_turns)
                    if pre_image_highlight_path == '' and pre_gui_position == '' and pre_gui_xpath == '' :
                        break
                except Exception as e:
                    logger.info(f'Val Error: {e}')



        # print(pre_file_path)
        pre_ui_path = read_json(pre_file_path)["best_path"]
        pre_ui_bounds = read_json(pre_file_path)["best_path_bounds"]
        val_ui_path = pre_ui_path
        val_ui_bounds = pre_ui_bounds
        if pre_image_highlight_path != '' and pre_gui_position != '' and pre_gui_xpath != '' and os.path.isfile(val_file_path):
            val_ui_path = read_json(val_file_path)["best_path"]
            val_ui_bounds = read_json(val_file_path)["best_path_bounds"]
        
        tgt_ui_path = tgt_gui_xpath
        tgt_ui_bounds = list(tgt_gui_position)
        

        patch_candidates_dict[instance] = {}
        for i in range(0, 1):
            patch_candidates_dict[instance][i] = {}
            patch_candidates_dict[instance][i]['bounds'] = f'[{pre_ui_bounds[0]},{pre_ui_bounds[1]}][{pre_ui_bounds[2]},{pre_ui_bounds[3]}]'
            patch_candidates_dict[instance][i]['xpath'] = pre_ui_path.replace('[0]','').replace('//','/')
        
        logger.info(f"PRE_UI_bounds: {pre_ui_bounds}, PRE_UI_PATH: {pre_ui_path.replace('[0]','').replace('//','/')}")
        logger.info(f"VAL_UI_bounds: {val_ui_bounds}, VAL_UI_PATH: {val_ui_path.replace('[0]','').replace('//','/')}")
        logger.info(f"TGT_UI_bounds: {tgt_ui_bounds}, TGT_UI_PATH: {tgt_ui_path}")

        if pre_ui_bounds == tgt_ui_bounds or val_ui_bounds == tgt_ui_bounds:
            match_result = 'YES'
            success_fixes += 1
        else:
            match_result = 'NO'

        logger.info(f"MATCH RESULT = {match_result}")
        # time.sleep(20)

        # if instance_no > 10:
        #     break
    # print(task_instances)
    save_json_file(os.path.join(args.patch_dir, 'patches_llm.json'), patch_candidates_dict)

    logger.info(f"Resolved/All={success_fixes}/{len(task_instances)}, ACC={success_fixes/len(task_instances)*100}%")
    return


    instance_path = r"自适应场景数据_20241129\dev_dataset\should_find\0a82d28c2a2c44edaf72a78f78cae6e9"
    ori_screenshot_path = r"自适应场景数据_20241129\dev_dataset\should_find\0a82d28c2a2c44edaf72a78f78cae6e9\original.png"
    ori_xml_file_path = r"自适应场景数据_20241129\dev_dataset\should_find\0a82d28c2a2c44edaf72a78f78cae6e9\original.json"
    ori_xpath_file_path = r"自适应场景数据_20241129\dev_dataset\should_find\0a82d28c2a2c44edaf72a78f78cae6e9\original.txt"
    ori_gui_position, ori_image_highlight, ori_gui_xpath = ori_ui_position(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)

    updata_screenshot_path = r"自适应场景数据_20241129\dev_dataset\should_find\0a82d28c2a2c44edaf72a78f78cae6e9\1258918f6c594449a0a24a9045514f17.jpeg"
    updata_xml_file_path = r"自适应场景数据_20241129\dev_dataset\should_find\0a82d28c2a2c44edaf72a78f78cae6e9\1258918f6c594449a0a24a9045514f17.json"

    update_gui_position = target_ui_position(instance_path, ori_gui_position, ori_image_highlight, ori_gui_xpath, ori_screenshot_path, updata_screenshot_path, updata_xml_file_path)

    



def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="run")
    parser.add_argument("--output_dir", type=str, default="result")
    parser.add_argument("--output_file", type=str, default="outputs.jsonl")
    # parser.add_argument("--base_model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    # parser.add_argument("--base_model", type=str, default="qwen2.5-vl-72b-instruct")

    parser.add_argument("--task_dir", type=str, default=r"自适应场景数据_20241129/dev_dataset/should_find")
    parser.add_argument("--patch_dir", type=str, default=r"自适应场景数据_20241129/dev_dataset/patch_candidates")


    

    return parser.parse_args()

if __name__ == "__main__":
    
    args = get_args()
    

    args.min_pixels = 720 * 1000
    args.max_pixels = 1920 * 1080

    args.max_tries = 5 # 最大尝试预测的次数
    args.max_val_turns = 3  # 验证反馈的次数

    base_model = args.base_model
    args.output_dir = f'{args.output_dir}_{base_model.replace('/','_')}' 
    if args.max_val_turns == 0:
        log_type = 'pre'
    else:
        log_type = f'pre_val_{args.max_val_turns}'

    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        filename=f'{base_model.replace('/','_')}_{log_type}.log',   # 设置日志文件路径
        filemode='w',  # 可选: 'w' 表示每次运行覆盖，'a' 表示追加
        encoding='utf-8'  # ✅ 添加这一行解决乱码问题
    )

    logger = logging.getLogger(__name__)

    logger.info(args)

    if 'Qwen' in args.base_model:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.base_model, torch_dtype="auto", device_map="auto"
        )
        # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #     args.base_model,
        #     torch_dtype=torch.bfloat16,
        #     attn_implementation="flash_attention_2",
        #     device_map="auto",
        # )


        # 量化配置：启用 8bit 加载
        # bnb_config = BitsAndBytesConfig(
        #     load_in_8bit=True,
        #     llm_int8_threshold=6.0,
        #     llm_int8_skip_modules=None,
        #     llm_int8_enable_fp32_cpu_offload=False  # 如果内存不够，可以设为 True
        # )

        # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #     args.base_model,
        #     quantization_config=bnb_config,
        #     device_map="auto",  # 注意：8bit 只能配合 auto 或具体 device map
        # )
        
        processor = AutoProcessor.from_pretrained(
            args.base_model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
        )
    
    gui_match()
    