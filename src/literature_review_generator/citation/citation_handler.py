"""
Citation management implementation for literature reviews.

This module handles citation index construction, formatting in multiple styles,
inline citation injection, and bibliography generation.
"""

import logging
import re
from typing import Dict, List, Optional

from ..core.interfaces import ICitationHandler, CitationError
from ..core.models import Citation, CitationStyle, ResearchPaper


logger = logging.getLogger(__name__)


class CitationHandler(ICitationHandler):
    """Citation management system supporting multiple citation styles."""
    
    def __init__(self, default_style: CitationStyle = CitationStyle.APA):
        """Initialize the citation handler.
        
        Args:
            default_style: Default citation style to use.
        """
        self.default_style = default_style
        self.citation_counters = {}  # Track citation usage
        
    def create_citation_index(self, papers: List[ResearchPaper]) -> Dict[str, Citation]:
        """Create citation index from paper metadata.
        
        Args:
            papers: List of research papers.
            
        Returns:
            Dictionary mapping paper IDs to citations.
            
        Raises:
            CitationError: If citation creation fails.
        """
        logger.info(f"Creating citation index for {len(papers)} papers")
        
        try:
            citation_index = {}
            used_keys = set()
            
            for paper in papers:
                # Generate unique citation key
                citation_key = self._generate_citation_key(paper, used_keys)
                used_keys.add(citation_key)
                
                # Create citation for each supported style
                citation = Citation(
                    paper_id=paper.id,
                    citation_key=citation_key,
                    formatted_citation=self.format_citation(paper, self.default_style.value),
                    style=self.default_style,
                    authors=paper.authors.copy(),
                    year=paper.year,
                    title=paper.title
                )
                
                citation_index[paper.id] = citation
            
            logger.info(f"Created citation index with {len(citation_index)} citations")
            return citation_index
            
        except Exception as e:
            raise CitationError(f"Failed to create citation index: {e}")
    
    def _generate_citation_key(self, paper: ResearchPaper, used_keys: set) -> str:
        """Generate a unique citation key for a paper.
        
        Args:
            paper: Research paper.
            used_keys: Set of already used citation keys.
            
        Returns:
            Unique citation key.
        """
        # Extract first author's last name
        if paper.authors:
            first_author = paper.authors[0]
            # Extract last name (assume format "Last, First" or "First Last")
            if ',' in first_author:
                last_name = first_author.split(',')[0].strip()
            else:
                parts = first_author.strip().split()
                last_name = parts[-1] if parts else "Unknown"
        else:
            last_name = "Unknown"
        
        # Clean last name (remove non-alphanumeric characters)
        last_name = re.sub(r'[^a-zA-Z]', '', last_name)
        
        # Create base key
        base_key = f"{last_name}{paper.year}"
        
        # Ensure uniqueness
        citation_key = base_key
        counter = 1
        while citation_key in used_keys:
            citation_key = f"{base_key}{chr(96 + counter)}"  # a, b, c, etc.
            counter += 1
        
        return citation_key
    
    def format_citation(self, paper: ResearchPaper, style: str = "apa") -> str:
        """Format a single citation.
        
        Args:
            paper: Research paper to cite.
            style: Citation style (apa, mla, chicago).
            
        Returns:
            Formatted citation string.
            
        Raises:
            CitationError: If formatting fails.
        """
        try:
            style_lower = style.lower()
            
            if style_lower == "apa":
                return self._format_apa_citation(paper)
            elif style_lower == "mla":
                return self._format_mla_citation(paper)
            elif style_lower == "chicago":
                return self._format_chicago_citation(paper)
            else:
                raise CitationError(f"Unsupported citation style: {style}")
                
        except Exception as e:
            raise CitationError(f"Failed to format citation for paper {paper.id}: {e}")
    
    def _format_apa_citation(self, paper: ResearchPaper) -> str:
        """Format citation in APA style.
        
        Args:
            paper: Research paper.
            
        Returns:
            APA-formatted citation.
        """
        # Format authors
        if not paper.authors:
            authors_str = "Unknown Author"
        elif len(paper.authors) == 1:
            authors_str = self._format_apa_author(paper.authors[0])
        elif len(paper.authors) == 2:
            author1 = self._format_apa_author(paper.authors[0])
            author2 = self._format_apa_author(paper.authors[1])
            authors_str = f"{author1}, & {author2}"
        else:
            # Multiple authors
            formatted_authors = [self._format_apa_author(author) for author in paper.authors[:6]]
            if len(paper.authors) > 6:
                authors_str = ", ".join(formatted_authors) + ", ... " + self._format_apa_author(paper.authors[-1])
            else:
                authors_str = ", ".join(formatted_authors[:-1]) + f", & {formatted_authors[-1]}"
        
        # Format title (sentence case)
        title = self._to_sentence_case(paper.title)
        
        # Format journal (if available)
        journal_part = ""
        if paper.journal:
            journal_part = f" {paper.journal}."
        
        # Format DOI (if available)
        doi_part = ""
        if paper.doi:
            doi_clean = paper.doi.replace("doi:", "").replace("DOI:", "")
            if not doi_clean.startswith("10."):
                doi_clean = f"10.{doi_clean}" if doi_clean else ""
            if doi_clean:
                doi_part = f" https://doi.org/{doi_clean}"
        
        return f"{authors_str} ({paper.year}). {title}.{journal_part}{doi_part}"
    
    def _format_mla_citation(self, paper: ResearchPaper) -> str:
        """Format citation in MLA style.
        
        Args:
            paper: Research paper.
            
        Returns:
            MLA-formatted citation.
        """
        # Format first author (Last, First)
        if not paper.authors:
            authors_str = "Unknown Author"
        else:
            first_author = self._format_mla_author(paper.authors[0])
            if len(paper.authors) == 1:
                authors_str = first_author
            elif len(paper.authors) == 2:
                second_author = self._format_mla_author_subsequent(paper.authors[1])
                authors_str = f"{first_author}, and {second_author}"
            else:
                authors_str = f"{first_author}, et al"
        
        # Format title (title case, in quotes)
        title = f'"{paper.title}"'
        
        # Format journal and year
        journal_part = ""
        if paper.journal:
            journal_part = f" {paper.journal},"
        
        return f"{authors_str}. {title}.{journal_part} {paper.year}."
    
    def _format_chicago_citation(self, paper: ResearchPaper) -> str:
        """Format citation in Chicago style.
        
        Args:
            paper: Research paper.
            
        Returns:
            Chicago-formatted citation.
        """
        # Format authors
        if not paper.authors:
            authors_str = "Unknown Author"
        elif len(paper.authors) == 1:
            authors_str = self._format_chicago_author(paper.authors[0])
        else:
            first_author = self._format_chicago_author(paper.authors[0])
            if len(paper.authors) == 2:
                second_author = self._format_chicago_author_subsequent(paper.authors[1])
                authors_str = f"{first_author} and {second_author}"
            else:
                authors_str = f"{first_author} et al"
        
        # Format title (title case, in quotes)
        title = f'"{paper.title}"'
        
        # Format journal and year
        journal_part = ""
        if paper.journal:
            journal_part = f" {paper.journal}"
        
        return f"{authors_str}. {title}.{journal_part} ({paper.year})."
    
    def _format_apa_author(self, author: str) -> str:
        """Format author name for APA style."""
        author = author.strip()
        if ',' in author:
            # Already in "Last, First" format
            parts = author.split(',', 1)
            last_name = parts[0].strip()
            first_names = parts[1].strip()
            # Convert first names to initials
            initials = self._get_initials(first_names)
            return f"{last_name}, {initials}"
        else:
            # "First Last" format
            parts = author.split()
            if len(parts) >= 2:
                last_name = parts[-1]
                first_names = ' '.join(parts[:-1])
                initials = self._get_initials(first_names)
                return f"{last_name}, {initials}"
            else:
                return author
    
    def _format_mla_author(self, author: str) -> str:
        """Format first author name for MLA style."""
        author = author.strip()
        if ',' in author:
            return author  # Already in "Last, First" format
        else:
            parts = author.split()
            if len(parts) >= 2:
                return f"{parts[-1]}, {' '.join(parts[:-1])}"
            else:
                return author
    
    def _format_mla_author_subsequent(self, author: str) -> str:
        """Format subsequent author names for MLA style."""
        author = author.strip()
        if ',' in author:
            parts = author.split(',', 1)
            return f"{parts[1].strip()} {parts[0].strip()}"
        else:
            return author
    
    def _format_chicago_author(self, author: str) -> str:
        """Format first author name for Chicago style."""
        return self._format_mla_author(author)  # Same as MLA for first author
    
    def _format_chicago_author_subsequent(self, author: str) -> str:
        """Format subsequent author names for Chicago style."""
        return self._format_mla_author_subsequent(author)  # Same as MLA
    
    def _get_initials(self, names: str) -> str:
        """Get initials from first names."""
        parts = names.split()
        initials = []
        for part in parts:
            if part and part[0].isalpha():
                initials.append(f"{part[0].upper()}.")
        return " ".join(initials)
    
    def _to_sentence_case(self, title: str) -> str:
        """Convert title to sentence case for APA style."""
        if not title:
            return title
        
        # Capitalize first letter and after colons
        result = title.lower()
        result = result[0].upper() + result[1:] if len(result) > 1 else result.upper()
        
        # Capitalize after colons and periods
        result = re.sub(r'([:.]\s*)([a-z])', lambda m: m.group(1) + m.group(2).upper(), result)
        
        return result
    
    def inject_citations(self, text: str, cited_papers: List[str], 
                        citation_index: Dict[str, Citation]) -> str:
        """Inject inline citations into text.
        
        Args:
            text: Text to inject citations into.
            cited_papers: List of paper IDs to cite.
            citation_index: Citation index.
            
        Returns:
            Text with inline citations.
            
        Raises:
            CitationError: If citation injection fails.
        """
        try:
            # This is a simplified implementation
            # In a full implementation, you would use NLP to identify claims and match them to papers
            
            if not cited_papers:
                return text
            
            # Get citation keys for the papers
            citation_keys = []
            for paper_id in cited_papers:
                if paper_id in citation_index:
                    citation_keys.append(citation_index[paper_id].citation_key)
            
            if not citation_keys:
                return text
            
            # Add citation at the end of the text (simplified approach)
            if len(citation_keys) == 1:
                citation_text = f" ({citation_keys[0]})"
            else:
                citation_text = f" ({'; '.join(citation_keys)})"
            
            # Add citation before the last period if it exists
            if text.endswith('.'):
                return text[:-1] + citation_text + '.'
            else:
                return text + citation_text
                
        except Exception as e:
            raise CitationError(f"Failed to inject citations: {e}")
    
    def generate_bibliography(self, citations: List[Citation]) -> str:
        """Generate bibliography section.
        
        Args:
            citations: List of citations to include.
            
        Returns:
            Formatted bibliography.
            
        Raises:
            CitationError: If bibliography generation fails.
        """
        logger.info(f"Generating bibliography with {len(citations)} citations")
        
        try:
            if not citations:
                return "## References\n\nNo references available."
            
            # Sort citations alphabetically by citation key
            sorted_citations = sorted(citations, key=lambda c: c.citation_key.lower())
            
            # Generate bibliography
            bibliography_lines = ["## References", ""]
            
            for citation in sorted_citations:
                bibliography_lines.append(citation.formatted_citation)
            
            return "\n".join(bibliography_lines)
            
        except Exception as e:
            raise CitationError(f"Failed to generate bibliography: {e}")
    
    def validate_citations(self, citations: List[Citation], 
                          paper_ids: List[str]) -> Dict[str, List[str]]:
        """Validate that citations reference papers in the corpus.
        
        Args:
            citations: List of citations.
            paper_ids: List of valid paper IDs.
            
        Returns:
            Dictionary with validation results.
        """
        valid_ids = set(paper_ids)
        results = {
            "valid_citations": [],
            "invalid_citations": [],
            "missing_papers": []
        }
        
        cited_paper_ids = set()
        
        for citation in citations:
            if citation.paper_id in valid_ids:
                results["valid_citations"].append(citation.citation_key)
                cited_paper_ids.add(citation.paper_id)
            else:
                results["invalid_citations"].append(citation.citation_key)
        
        # Find papers not cited
        for paper_id in paper_ids:
            if paper_id not in cited_paper_ids:
                results["missing_papers"].append(paper_id)
        
        return results
    
    def get_citation_coverage(self, citations: List[Citation], 
                            total_papers: int) -> float:
        """Calculate citation coverage percentage.
        
        Args:
            citations: List of citations.
            total_papers: Total number of papers in corpus.
            
        Returns:
            Citation coverage as a percentage (0.0 to 1.0).
        """
        if total_papers == 0:
            return 0.0
        
        return len(citations) / total_papers
    
    def update_citation_style(self, citations: List[Citation], 
                            new_style: CitationStyle,
                            papers: List[ResearchPaper]) -> List[Citation]:
        """Update citations to use a different style.
        
        Args:
            citations: Current citations.
            new_style: New citation style.
            papers: Original research papers.
            
        Returns:
            Updated citations with new formatting.
        """
        logger.info(f"Updating {len(citations)} citations to {new_style.value} style")
        
        # Create paper lookup
        paper_lookup = {paper.id: paper for paper in papers}
        
        updated_citations = []
        for citation in citations:
            if citation.paper_id in paper_lookup:
                paper = paper_lookup[citation.paper_id]
                new_formatted = self.format_citation(paper, new_style.value)
                
                updated_citation = Citation(
                    paper_id=citation.paper_id,
                    citation_key=citation.citation_key,
                    formatted_citation=new_formatted,
                    style=new_style,
                    authors=citation.authors,
                    year=citation.year,
                    title=citation.title
                )
                updated_citations.append(updated_citation)
        
        return updated_citations