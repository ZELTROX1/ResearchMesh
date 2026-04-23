#!/usr/bin/env python3
"""
Streamlit app for the Literature Review Generator.
"""

import streamlit as st
import logging
import traceback
import warnings
import os
from typing import List
import json

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Set environment variables to suppress tokenizer warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.literature_review_generator.core.models import ResearchPaper
from src.literature_review_generator.core.pipeline import LiteratureReviewPipeline

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Literature Review Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    """Main Streamlit application."""
    
    st.title("📚 Literature Review Generator")
    st.markdown("Generate comprehensive literature reviews from research paper abstracts using advanced NLP techniques.")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        st.subheader("Models")
        embedding_model = st.selectbox(
            "Embedding Model",
            ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2"],
            help="Choose the sentence transformer model for semantic analysis"
        )
        
        # Topic modeling settings
        st.subheader("Topic Modeling")
        min_topics = st.slider("Minimum Topics", 2, 5, 2)
        max_topics = st.slider("Maximum Topics", 5, 15, 10)
        
        # Processing options
        st.subheader("Processing")
        enable_parallel = st.checkbox("Enable Parallel Processing", True)
        
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📝 Input Papers")
        
        # Input method selection
        input_method = st.radio(
            "Choose input method:",
            ["Manual Entry", "Sample Data", "JSON Upload"]
        )
        
        papers = []
        
        if input_method == "Manual Entry":
            st.subheader("Add Research Papers")
            
            # Dynamic paper input
            if 'num_papers' not in st.session_state:
                st.session_state.num_papers = 3
            
            num_papers = st.number_input(
                "Number of papers", 
                min_value=3, 
                max_value=20, 
                value=st.session_state.num_papers
            )
            st.session_state.num_papers = num_papers
            
            for i in range(num_papers):
                with st.expander(f"Paper {i+1}", expanded=(i < 3)):
                    title = st.text_input(f"Title {i+1}", key=f"title_{i}")
                    authors = st.text_input(f"Authors {i+1} (comma-separated)", key=f"authors_{i}")
                    year = st.number_input(f"Year {i+1}", min_value=1900, max_value=2030, value=2023, key=f"year_{i}")
                    abstract = st.text_area(f"Abstract {i+1}", height=100, key=f"abstract_{i}")
                    doi = st.text_input(f"DOI {i+1} (optional)", key=f"doi_{i}")
                    
                    if title and authors and abstract:
                        papers.append(ResearchPaper(
                            id=f"paper_{i+1}",
                            title=title,
                            authors=[a.strip() for a in authors.split(",")],
                            year=year,
                            abstract=abstract,
                            doi=doi or f"10.1000/example{i+1}"
                        ))
        
        elif input_method == "Sample Data":
            st.subheader("Using Sample Research Papers")
            papers = get_sample_papers()
            
            # Display sample papers
            for i, paper in enumerate(papers):
                with st.expander(f"Sample Paper {i+1}: {paper.title}"):
                    st.write(f"**Authors:** {', '.join(paper.authors)}")
                    st.write(f"**Year:** {paper.year}")
                    st.write(f"**Abstract:** {paper.abstract}")
        
        elif input_method == "JSON Upload":
            st.subheader("Upload JSON File")
            uploaded_file = st.file_uploader("Choose a JSON file", type="json")
            
            if uploaded_file is not None:
                try:
                    data = json.load(uploaded_file)
                    papers = [ResearchPaper(**paper_data) for paper_data in data]
                    st.success(f"Loaded {len(papers)} papers from JSON file")
                except Exception as e:
                    st.error(f"Error loading JSON file: {e}")
        
        # Display paper count
        if papers:
            st.success(f"✅ {len(papers)} papers ready for processing")
        else:
            st.warning("⚠️ Please add at least 3 papers to generate a literature review")
    
    with col2:
        st.header("🔬 Literature Review Generation")
        
        if len(papers) >= 3:
            if st.button("🚀 Generate Literature Review", type="primary"):
                generate_literature_review(papers, embedding_model, min_topics, max_topics, enable_parallel)
        else:
            st.info("Add at least 3 papers to generate a literature review")

def get_sample_papers() -> List[ResearchPaper]:
    """Get sample research papers for demonstration."""
    return [
        ResearchPaper(
            id="paper_1",
            title="Machine Learning Applications in Healthcare Diagnostics",
            authors=["Smith, J.", "Johnson, A.", "Williams, K."],
            year=2023,
            abstract="This research investigates machine learning algorithms for healthcare applications, focusing on diagnostic accuracy and treatment recommendation systems. We developed neural network models for medical diagnosis using convolutional neural networks and recurrent neural networks. The study evaluates various deep learning approaches for medical image analysis and patient data processing. Our experimental results demonstrate significant improvements in diagnostic accuracy compared to traditional methods, achieving 95% accuracy on medical image classification tasks. The proposed system shows promise for assisting medical professionals in clinical decision-making processes.",
            doi="10.1000/healthcare2023"
        ),
        ResearchPaper(
            id="paper_2",
            title="Natural Language Processing for Scientific Literature Analysis",
            authors=["Brown, K.", "Davis, L.", "Miller, R."],
            year=2023,
            abstract="We present a comprehensive study of natural language processing techniques for analyzing scientific literature and extracting meaningful insights from research papers. The research focuses on text mining, information extraction, and knowledge discovery from large corpora of scientific texts. Our approach uses transformer-based models for document classification, named entity recognition, and sentiment analysis of research content. The system processes large collections of scientific papers and extracts structured information including methodologies, findings, and research gaps. Experimental validation shows superior performance compared to baseline methods, with significant improvements in information extraction accuracy.",
            doi="10.1000/nlp2023"
        ),
        ResearchPaper(
            id="paper_3",
            title="Computer Vision for Autonomous Vehicle Navigation Systems",
            authors=["Wilson, M.", "Taylor, R.", "Anderson, P."],
            year=2023,
            abstract="This paper explores computer vision algorithms for autonomous vehicle navigation and control systems in complex urban environments. We develop advanced image processing techniques for object detection, lane recognition, and scene understanding using deep learning models. The research includes convolutional neural networks combined with reinforcement learning for optimal decision-making in real-time driving scenarios. Our approach demonstrates robust performance in various driving conditions including adverse weather and complex traffic situations. The experimental results show significant improvements in navigation accuracy and safety compared to existing autonomous driving systems.",
            doi="10.1000/cv2023"
        ),
        ResearchPaper(
            id="paper_4",
            title="Deep Learning Approaches for Predictive Analytics in Business Intelligence",
            authors=["Garcia, M.", "Rodriguez, C.", "Thompson, S."],
            year=2023,
            abstract="We investigate deep learning methodologies for predictive analytics and business intelligence applications in enterprise environments. The study focuses on developing neural network architectures for forecasting market trends, customer behavior analysis, and risk assessment. Our approach combines recurrent neural networks with attention mechanisms for time-series prediction and pattern recognition in business data. The research demonstrates the effectiveness of deep learning models in extracting actionable insights from complex business datasets. Experimental results show substantial improvements in prediction accuracy and decision support capabilities for strategic business planning.",
            doi="10.1000/business2023"
        ),
        ResearchPaper(
            id="paper_5",
            title="Reinforcement Learning for Robotics and Autonomous Systems Control",
            authors=["Lee, H.", "Chen, X.", "Kumar, V."],
            year=2023,
            abstract="This research explores reinforcement learning algorithms for robotics applications and autonomous systems control in dynamic environments. We develop deep Q-learning networks and policy gradient methods for robot navigation, manipulation, and decision-making tasks. The study includes multi-agent reinforcement learning for coordinated robot behavior and swarm intelligence applications. Our experimental framework tests various RL algorithms in simulated and real-world robotic scenarios including obstacle avoidance, path planning, and collaborative task execution. The results demonstrate superior performance compared to traditional control methods, with improved adaptability and learning efficiency in complex robotic applications.",
            doi="10.1000/robotics2023"
        )
    ]

def generate_literature_review(papers: List[ResearchPaper], embedding_model: str, min_topics: int, max_topics: int, enable_parallel: bool):
    """Generate literature review from papers."""
    
    with st.spinner("🔄 Processing papers and generating literature review..."):
        try:
            # Create progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Initialize pipeline using the default factory method
            status_text.text("Initializing pipeline...")
            progress_bar.progress(10)
            
            pipeline = LiteratureReviewPipeline.create_default(
                use_llm_if_available=True,
                include_quality_evaluator=True
            )
            
            # Update configuration for specific components
            pipeline.semantic_analyzer.model_name = embedding_model
            pipeline.topic_modeler.min_topics = min_topics
            pipeline.topic_modeler.max_topics = max_topics
            pipeline.preprocessor.enable_parallel = enable_parallel
            
            # Process papers
            status_text.text("Processing research papers...")
            progress_bar.progress(30)
            
            results = pipeline.process_corpus(papers)
            
            progress_bar.progress(100)
            status_text.text("✅ Literature review generated successfully!")
            
            # Display results
            display_results(results)
            
        except Exception as e:
            st.error(f"❌ Error generating literature review: {str(e)}")
            
            # Show detailed error in expander
            with st.expander("🔍 Error Details"):
                st.code(traceback.format_exc())

def display_results(results):
    """Display the generated literature review results."""
    
    st.success("🎉 Literature Review Generated Successfully!")
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Literature Review", "📊 Analysis Results", "🏷️ Topics", "📈 Statistics"])
    
    with tab1:
        st.header("Generated Literature Review")
        
        # Get the literature review from the results dictionary
        literature_review = results.get("literature_review")
        rendered_output = results.get("rendered_output")
        
        if literature_review:
            # Display metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Papers Analyzed", results.get("corpus_size", 0))
            with col2:
                if hasattr(literature_review, 'metadata') and literature_review.metadata:
                    # ReviewMetadata is a dataclass, not a dict
                    word_count = getattr(literature_review.metadata, 'word_count', 'N/A')
                    if hasattr(literature_review.metadata, 'quality_metrics') and literature_review.metadata.quality_metrics:
                        word_count = literature_review.metadata.quality_metrics.get('word_count', 'N/A')
                    st.metric("Word Count", word_count)
                else:
                    st.metric("Word Count", "N/A")
            with col3:
                st.metric("Processing Time", f"{results.get('processing_time', 0):.2f}s")
            
            # Display review content
            st.subheader("📖 Review Content")
            
            # If we have rendered output, display that
            if rendered_output:
                st.markdown(rendered_output)
            else:
                # Fallback to displaying literature review object attributes
                if hasattr(literature_review, 'introduction') and literature_review.introduction:
                    st.markdown("### Introduction")
                    st.markdown(literature_review.introduction)
                
                # Main sections
                if hasattr(literature_review, 'sections') and literature_review.sections:
                    for section in literature_review.sections:
                        st.markdown(f"### {section.title}")
                        st.markdown(section.content)
                
                # Conclusion
                if hasattr(literature_review, 'conclusion') and literature_review.conclusion:
                    st.markdown("### Conclusion")
                    st.markdown(literature_review.conclusion)
                
                # Bibliography
                if hasattr(literature_review, 'bibliography') and literature_review.bibliography:
                    st.markdown("### References")
                    for citation in literature_review.bibliography:
                        st.markdown(f"- {citation}")
        else:
            st.warning("No literature review content available")
    
    with tab2:
        st.header("Analysis Results")
        st.info("Detailed analysis results will be available once the full pipeline is implemented.")
        
        # Show basic information about what was processed
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Papers Processed", results.get("corpus_size", 0))
            st.metric("Output Format", results.get("output_format", "N/A"))
        
        with col2:
            st.metric("Processing Time", f"{results.get('processing_time', 0):.2f}s")
            if results.get("quality_metrics"):
                st.metric("Quality Evaluation", "✅ Available")
            else:
                st.metric("Quality Evaluation", "❌ Not Available")
    
    with tab3:
        st.header("Topic Analysis")
        st.info("Topic analysis results will be displayed here once the full pipeline is implemented.")
    
    with tab4:
        st.header("Processing Statistics")
        
        # Processing times
        st.subheader("⏱️ Processing Information")
        
        stats_data = [
            {"Metric": "Total Processing Time", "Value": f"{results.get('processing_time', 0):.3f} seconds"},
            {"Metric": "Papers Processed", "Value": str(results.get('corpus_size', 0))},
            {"Metric": "Output Format", "Value": results.get('output_format', 'N/A')},
            {"Metric": "Quality Metrics Available", "Value": "Yes" if results.get('quality_metrics') else "No"},
        ]
        
        st.dataframe(stats_data, use_container_width=True)

if __name__ == "__main__":
    main()