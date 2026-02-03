from .base import BaseLoader
from typing import Optional
import re

class PPTLoader(BaseLoader):
    """
    PowerPoint文件加载器
    """
    def __init__(self):
        """
        初始化PPT加载器
        """
        try:
            from pptx import Presentation
            self.Presentation = Presentation
        except ImportError:
            raise ImportError("Please install python-pptx: pip install python-pptx")
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载PowerPoint文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                clean_text: 是否清理文本
                include_notes: 是否包含备注
                include_images: 是否包含图片描述
                max_slides: 最大处理幻灯片数量
            
        Returns:
            加载的文本内容
        """
        clean_text = kwargs.get('clean_text', True)
        include_notes = kwargs.get('include_notes', True)
        include_images = kwargs.get('include_images', False)
        max_slides = kwargs.get('max_slides', None)
        
        try:
            prs = self.Presentation(path)
            text = ''
            slide_count = 0
            
            for slide_num, slide in enumerate(prs.slides):
                if max_slides is not None and slide_count >= max_slides:
                    break
                
                slide_text = f"[Slide {slide_num + 1}]\n"
                
                # 提取幻灯片内容
                slide_content = self._extract_slide_content(slide)
                if slide_content:
                    if clean_text:
                        slide_content = self._clean_text(slide_content)
                    slide_text += f"{slide_content}\n"
                
                # 提取备注
                if include_notes:
                    notes = self._extract_notes(slide)
                    if notes:
                        if clean_text:
                            notes = self._clean_text(notes)
                        slide_text += f"[Notes]\n{notes}\n"
                
                # 提取图片描述
                if include_images:
                    images = self._extract_images(slide)
                    if images:
                        if clean_text:
                            images = self._clean_text(images)
                        slide_text += f"[Images]\n{images}\n"
                
                text += slide_text + '\n'
                slide_count += 1
            
            if max_slides is not None and slide_count >= max_slides:
                text += f"\n... (truncated to {max_slides} slides)"
            
            return text
        except Exception as e:
            raise Exception(f"Error loading PowerPoint file {path}: {str(e)}")
    
    def _extract_slide_content(self, slide) -> str:
        """
        提取幻灯片内容
        
        Args:
            slide: 幻灯片对象
            
        Returns:
            提取的内容
        """
        content = ''
        
        for shape in slide.shapes:
            if hasattr(shape, 'text'):
                shape_text = shape.text
                if shape_text.strip():
                    content += f"{shape_text}\n"
            elif hasattr(shape, 'table'):
                # 提取表格
                table_text = self._extract_table(shape.table)
                if table_text:
                    content += f"[Table]\n{table_text}\n"
        
        return content
    
    def _extract_notes(self, slide) -> str:
        """
        提取幻灯片备注
        
        Args:
            slide: 幻灯片对象
            
        Returns:
            提取的备注
        """
        notes = ''
        if slide.has_notes_slide:
            notes_slide = slide.notes_slide
            for shape in notes_slide.shapes:
                if hasattr(shape, 'text'):
                    shape_text = shape.text
                    if shape_text.strip():
                        notes += f"{shape_text}\n"
        return notes
    
    def _extract_images(self, slide) -> str:
        """
        提取幻灯片图片描述
        
        Args:
            slide: 幻灯片对象
            
        Returns:
            提取的图片描述
        """
        images = []
        image_count = 0
        
        for shape in slide.shapes:
            if shape.shape_type == 13:  # 图片类型
                image_count += 1
                images.append(f"Image {image_count}: {shape.name}")
        
        return '\n'.join(images)
    
    def _extract_table(self, table) -> str:
        """
        提取表格内容
        
        Args:
            table: 表格对象
            
        Returns:
            提取的表格文本
        """
        table_text = ''
        
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                cell_text = cell.text
                row_cells.append(cell_text)
            row_text = ' | '.join(row_cells)
            table_text += row_text + '\n'
        
        return table_text
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        return text

# 注册加载器
from .base import LoaderFactory
LoaderFactory.register_loader('ppt', PPTLoader)
LoaderFactory.register_loader('pptx', PPTLoader)
