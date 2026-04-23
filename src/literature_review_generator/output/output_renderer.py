"""
Multi-format output renderer for literature reviews.

This module implements output rendering in multiple formats (Markdown, JSON)
with round-trip preservation capabilities and proper formatting.
"""

import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..core.interfaces import IOutputRenderer, RenderingError
from ..core.models import (
    Citation,
    CitationStyle,
    LiteratureReview,
    ReviewMetadata,
    ThematicSection,
)


logger = logging.getLogger(__name__)


class OutputRenderer(IOutputRenderer):
    """Multi-format output renderer supporting Markdown and JSON."""
    
    def __init__(self):
        """Initialize the output renderer."""
        pass
    
    def render_markdown(self, review: LiteratureReview) -> str:
        """Render literature review as Markdown.
        
        Args:
            review: Literature review to render.
            
        Returns:
            Markdown-formatted text.
            
        Raises:
            RenderingError: If rendering fails.
        """
        logger.info("Rendering literature review as Markdown")
        
        try:
            markdown_parts = []
            
            # Title and metadata
            markdown_parts.append("# Literature Review")
            markdown_parts.append("")
            
            # Add generation metadata
            if review.metadata:
                markdown_parts.append("## Metadata")
                markdown_parts.append("")
                markdown_parts.append(f"- **Generated**: {review.metadata.generation_time.strftime('%Y-%m-%d %H:%M:%S')}")
                markdown_parts.append(f"- **Corpus Size**: {review.metadata.corpus_size} papers")
                markdown_parts.append(f"- **Processing Time**: {review.metadata.processing_time:.2f} seconds")
                markdown_parts.append(f"- **Word Count**: {review.total_word_count} words")
                markdown_parts.append(f"- **Citation Coverage**: {review.citation_coverage:.1%}")
                markdown_parts.append("")
            
            # Introduction
            if review.introduction:
                markdown_parts.append("## Introduction")
                markdown_parts.append("")
                markdown_parts.append(review.introduction)
                markdown_parts.append("")
            
            # Thematic sections
            if review.thematic_sections:
                for section in review.thematic_sections:
                    # Clean section title for markdown header
                    clean_title = self._clean_markdown_header(section.title)
                    markdown_parts.append(f"## {clean_title}")
                    markdown_parts.append("")
                    markdown_parts.append(section.content)
                    markdown_parts.append("")
            
            # Methodology comparison
            if review.methodology_comparison:
                markdown_parts.append("## Methodology Comparison")
                markdown_parts.append("")
                markdown_parts.append(review.methodology_comparison)
                markdown_parts.append("")
            
            # Research gaps
            if review.research_gaps:
                markdown_parts.append("## Research Gaps and Future Directions")
                markdown_parts.append("")
                markdown_parts.append(review.research_gaps)
                markdown_parts.append("")
            
            # Conclusion
            if review.conclusion:
                markdown_parts.append("## Conclusion")
                markdown_parts.append("")
                markdown_parts.append(review.conclusion)
                markdown_parts.append("")
            
            # Bibliography
            if review.bibliography:
                markdown_parts.append("## References")
                markdown_parts.append("")
                for citation in sorted(review.bibliography, key=lambda c: c.citation_key.lower()):
                    markdown_parts.append(f"- {citation.formatted_citation}")
                markdown_parts.append("")
            
            markdown_text = "\n".join(markdown_parts)
            
            logger.info(f"Markdown rendering completed: {len(markdown_text)} characters")
            return markdown_text
            
        except Exception as e:
            raise RenderingError(f"Failed to render Markdown: {e}")
    
    def render_json(self, review: LiteratureReview) -> Dict[str, Any]:
        """Render literature review as JSON.
        
        Args:
            review: Literature review to render.
            
        Returns:
            JSON-serializable dictionary.
            
        Raises:
            RenderingError: If rendering fails.
        """
        logger.info("Rendering literature review as JSON")
        
        try:
            json_data = {
                "metadata": {
                    "generation_time": review.metadata.generation_time.isoformat() if review.metadata else None,
                    "corpus_size": review.metadata.corpus_size if review.metadata else 0,
                    "processing_time": review.metadata.processing_time if review.metadata else 0.0,
                    "model_versions": review.metadata.model_versions if review.metadata else {},
                    "quality_metrics": review.metadata.quality_metrics if review.metadata else {},
                    "word_count": review.total_word_count,
                    "citation_coverage": review.citation_coverage,
                },
                "content": {
                    "introduction": review.introduction,
                    "thematic_sections": [
                        {
                            "title": section.title,
                            "content": section.content,
                            "topic_ids": section.topic_ids,
                            "cited_papers": section.cited_papers,
                            "word_count": section.word_count,
                        }
                        for section in review.thematic_sections
                    ],
                    "methodology_comparison": review.methodology_comparison,
                    "research_gaps": review.research_gaps,
                    "conclusion": review.conclusion,
                },
                "bibliography": [
                    {
                        "paper_id": citation.paper_id,
                        "citation_key": citation.citation_key,
                        "formatted_citation": citation.formatted_citation,
                        "style": citation.style.value,
                        "authors": citation.authors,
                        "year": citation.year,
                        "title": citation.title,
                    }
                    for citation in review.bibliography
                ],
                "format_version": "1.0",
                "generator": "Literature Review Generator",
            }
            
            logger.info("JSON rendering completed")
            return json_data
            
        except Exception as e:
            raise RenderingError(f"Failed to render JSON: {e}")
    
    def parse_json(self, json_data: Dict[str, Any]) -> LiteratureReview:
        """Parse JSON data back to LiteratureReview object.
        
        Args:
            json_data: JSON data to parse.
            
        Returns:
            Reconstructed LiteratureReview object.
            
        Raises:
            RenderingError: If parsing fails.
        """
        logger.info("Parsing JSON data to LiteratureReview object")
        
        try:
            # Parse metadata
            metadata_data = json_data.get("metadata", {})
            metadata = None
            if metadata_data:
                generation_time = datetime.fromisoformat(metadata_data["generation_time"]) if metadata_data.get("generation_time") else datetime.now()
                metadata = ReviewMetadata(
                    generation_time=generation_time,
                    corpus_size=metadata_data.get("corpus_size", 0),
                    processing_time=metadata_data.get("processing_time", 0.0),
                    model_versions=metadata_data.get("model_versions", {}),
                    quality_metrics=metadata_data.get("quality_metrics", {}),
                )
            
            # Parse content
            content_data = json_data.get("content", {})
            
            # Parse thematic sections
            thematic_sections = []
            for section_data in content_data.get("thematic_sections", []):
                section = ThematicSection(
                    title=section_data.get("title", ""),
                    content=section_data.get("content", ""),
                    topic_ids=section_data.get("topic_ids", []),
                    cited_papers=section_data.get("cited_papers", []),
                    word_count=section_data.get("word_count", 0),
                )
                thematic_sections.append(section)
            
            # Parse bibliography
            bibliography = []
            for citation_data in json_data.get("bibliography", []):
                citation = Citation(
                    paper_id=citation_data.get("paper_id", ""),
                    citation_key=citation_data.get("citation_key", ""),
                    formatted_citation=citation_data.get("formatted_citation", ""),
                    style=CitationStyle(citation_data.get("style", "apa")),
                    authors=citation_data.get("authors", []),
                    year=citation_data.get("year", 0),
                    title=citation_data.get("title", ""),
                )
                bibliography.append(citation)
            
            # Create LiteratureReview object
            review = LiteratureReview(
                introduction=content_data.get("introduction", ""),
                thematic_sections=thematic_sections,
                methodology_comparison=content_data.get("methodology_comparison", ""),
                research_gaps=content_data.get("research_gaps", ""),
                conclusion=content_data.get("conclusion", ""),
                bibliography=bibliography,
                metadata=metadata or ReviewMetadata(
                    generation_time=datetime.now(),
                    corpus_size=0,
                    processing_time=0.0,
                    model_versions={},
                ),
            )
            
            logger.info("JSON parsing completed")
            return review
            
        except Exception as e:
            raise RenderingError(f"Failed to parse JSON: {e}")
    
    def markdown_to_json(self, markdown_text: str) -> Dict[str, Any]:
        """Convert Markdown text to JSON format.
        
        Args:
            markdown_text: Markdown text to convert.
            
        Returns:
            JSON-serializable dictionary.
            
        Raises:
            RenderingError: If conversion fails.
        """
        logger.info("Converting Markdown to JSON format")
        
        try:
            # Parse markdown structure
            sections = self._parse_markdown_sections(markdown_text)
            
            # Extract content sections
            content = {
                "introduction": sections.get("Introduction", ""),
                "thematic_sections": self._extract_thematic_sections(sections),
                "methodology_comparison": sections.get("Methodology Comparison", ""),
                "research_gaps": sections.get("Research Gaps and Future Directions", ""),
                "conclusion": sections.get("Conclusion", ""),
            }
            
            # Extract bibliography
            bibliography = self._extract_bibliography_from_markdown(sections.get("References", ""))
            
            # Extract metadata if present
            metadata = self._extract_metadata_from_markdown(sections.get("Metadata", ""))
            
            json_data = {
                "metadata": metadata,
                "content": content,
                "bibliography": bibliography,
                "format_version": "1.0",
                "generator": "Literature Review Generator",
            }
            
            logger.info("Markdown to JSON conversion completed")
            return json_data
            
        except Exception as e:
            raise RenderingError(f"Failed to convert Markdown to JSON: {e}")
    
    def _clean_markdown_header(self, title: str) -> str:
        """Clean title for use as markdown header.
        
        Args:
            title: Original title.
            
        Returns:
            Cleaned title suitable for markdown header.
        """
        # Remove markdown special characters and clean up
        cleaned = re.sub(r'[#*`\[\]()]', '', title)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned
    
    def _parse_markdown_sections(self, markdown_text: str) -> Dict[str, str]:
        """Parse markdown text into sections.
        
        Args:
            markdown_text: Markdown text to parse.
            
        Returns:
            Dictionary mapping section names to content.
        """
        sections = {}
        current_section = None
        current_content = []
        
        lines = markdown_text.split('\n')
        
        for line in lines:
            # Check for section headers (## Header)
            if line.startswith('## '):
                # Save previous section
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                
                # Start new section
                current_section = line[3:].strip()
                current_content = []
            elif current_section:
                current_content.append(line)
        
        # Save last section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def _extract_thematic_sections(self, sections: Dict[str, str]) -> List[Dict[str, Any]]:
        """Extract thematic sections from parsed sections.
        
        Args:
            sections: Parsed markdown sections.
            
        Returns:
            List of thematic section dictionaries.
        """
        thematic_sections = []
        
        # Identify thematic sections (exclude standard sections)
        standard_sections = {
            "Literature Review", "Metadata", "Introduction", 
            "Methodology Comparison", "Research Gaps and Future Directions",
            "Conclusion", "References"
        }
        
        for title, content in sections.items():
            if title not in standard_sections and content.strip():
                section_data = {
                    "title": title,
                    "content": content,
                    "topic_ids": [],  # Cannot extract from markdown
                    "cited_papers": [],  # Cannot extract from markdown
                    "word_count": len(content.split()),
                }
                thematic_sections.append(section_data)
        
        return thematic_sections
    
    def _extract_bibliography_from_markdown(self, references_text: str) -> List[Dict[str, Any]]:
        """Extract bibliography from markdown references section.
        
        Args:
            references_text: References section text.
            
        Returns:
            List of citation dictionaries.
        """
        bibliography = []
        
        if not references_text.strip():
            return bibliography
        
        # Parse reference list items
        lines = references_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('- '):
                citation_text = line[2:].strip()
                if citation_text:
                    # Create basic citation entry
                    # Note: Full parsing would require more sophisticated citation parsing
                    citation_data = {
                        "paper_id": f"paper_{len(bibliography)}",
                        "citation_key": f"ref{len(bibliography) + 1}",
                        "formatted_citation": citation_text,
                        "style": "apa",
                        "authors": [],  # Cannot extract reliably from formatted citation
                        "year": self._extract_year_from_citation(citation_text),
                        "title": "",  # Cannot extract reliably from formatted citation
                    }
                    bibliography.append(citation_data)
        
        return bibliography
    
    def _extract_metadata_from_markdown(self, metadata_text: str) -> Dict[str, Any]:
        """Extract metadata from markdown metadata section.
        
        Args:
            metadata_text: Metadata section text.
            
        Returns:
            Metadata dictionary.
        """
        metadata = {
            "generation_time": datetime.now().isoformat(),
            "corpus_size": 0,
            "processing_time": 0.0,
            "model_versions": {},
            "quality_metrics": {},
            "word_count": 0,
            "citation_coverage": 0.0,
        }
        
        if not metadata_text.strip():
            return metadata
        
        # Parse metadata items
        lines = metadata_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('- **') and '**:' in line:
                # Extract key-value pairs
                parts = line.split('**:', 1)
                if len(parts) == 2:
                    key = parts[0].replace('- **', '').strip()
                    value = parts[1].strip()
                    
                    # Map to metadata fields
                    if key == "Corpus Size":
                        try:
                            metadata["corpus_size"] = int(value.split()[0])
                        except (ValueError, IndexError):
                            pass
                    elif key == "Processing Time":
                        try:
                            metadata["processing_time"] = float(value.split()[0])
                        except (ValueError, IndexError):
                            pass
                    elif key == "Word Count":
                        try:
                            metadata["word_count"] = int(value.split()[0])
                        except (ValueError, IndexError):
                            pass
                    elif key == "Citation Coverage":
                        try:
                            # Parse percentage
                            percentage_str = value.replace('%', '')
                            metadata["citation_coverage"] = float(percentage_str) / 100.0
                        except ValueError:
                            pass
        
        return metadata
    
    def _extract_year_from_citation(self, citation_text: str) -> int:
        """Extract publication year from citation text.
        
        Args:
            citation_text: Formatted citation text.
            
        Returns:
            Publication year or 0 if not found.
        """
        # Look for 4-digit years in parentheses or standalone
        year_pattern = r'\b(19|20)\d{2}\b'
        matches = re.findall(year_pattern, citation_text)
        
        if matches:
            # Return the first valid year found
            for match in matches:
                year = int(match + citation_text[citation_text.find(match) + 2:citation_text.find(match) + 4])
                if 1900 <= year <= 2030:
                    return year
        
        return 0
    
    def validate_round_trip(self, original_review: LiteratureReview) -> bool:
        """Validate round-trip conversion (JSON -> Markdown -> JSON).
        
        Args:
            original_review: Original literature review.
            
        Returns:
            True if round-trip preserves essential data.
        """
        try:
            # Convert to JSON
            json_data = self.render_json(original_review)
            
            # Convert to Markdown
            markdown_text = self.render_markdown(original_review)
            
            # Convert back to JSON
            json_from_markdown = self.markdown_to_json(markdown_text)
            
            # Parse back to LiteratureReview
            reconstructed_review = self.parse_json(json_from_markdown)
            
            # Compare essential fields
            return (
                original_review.introduction == reconstructed_review.introduction and
                original_review.conclusion == reconstructed_review.conclusion and
                len(original_review.thematic_sections) == len(reconstructed_review.thematic_sections)
            )
            
        except Exception as e:
            logger.error(f"Round-trip validation failed: {e}")
            return False
    
    def get_format_info(self) -> Dict[str, Any]:
        """Get information about supported formats.
        
        Returns:
            Dictionary with format information.
        """
        return {
            "supported_formats": ["markdown", "json"],
            "markdown_features": [
                "Section headers",
                "Formatted text",
                "Bibliography lists",
                "Metadata tables"
            ],
            "json_features": [
                "Structured data",
                "Complete metadata",
                "Round-trip support",
                "Machine-readable format"
            ],
            "round_trip_support": True,
        }