#!/usr/bin/env python3
"""
INTEGRATED STREAMLIT APP WITH IMPROVED RAG SYSTEM
- Uses the improved RAG system from argo_expanded_vectordb_iteration
- Same UI as before but with better LLM/RAG backend
- Enhanced ChromaDB, better embeddings, and improved SQL generation
"""

import os
import sys
import json
import time
import traceback
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import datetime

# Import the improved comprehensive RAG system
try:
    from improved_rag_system import ComprehensiveRAGSystem
except ImportError as e:
    st.error(f"Error importing improved RAG system: {e}")
    st.error("Make sure improved_rag_system.py is in the same directory")
    st.stop()

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'initialized' not in st.session_state:
    st.session_state.initialized = False
if 'query_results' not in st.session_state:
    st.session_state.query_results = None
if 'show_more_data' not in st.session_state:
    st.session_state.show_more_data = False
if 'data_page' not in st.session_state:
    st.session_state.data_page = 0

def initialize_improved_rag():
    """Initialize the improved comprehensive RAG system"""
    try:
        st.info("🚀 Initializing improved RAG system with enhanced ChromaDB...")

        GROQ_API_KEY = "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"

        # Create the improved RAG system
        st.session_state.rag_system = ComprehensiveRAGSystem(GROQ_API_KEY)

        progress_bar = st.progress(0)
        status_text = st.empty()

        # Load semantic samples
        status_text.text("Loading semantic samples...")
        progress_bar.progress(20)
        st.session_state.rag_system.load_all_semantic_samples()

        # Check if ChromaDB collection already exists
        status_text.text("Checking ChromaDB collection...")
        progress_bar.progress(40)

        try:
            existing_collection = st.session_state.rag_system.client.get_collection(
                st.session_state.rag_system.collection_name
            )
            if existing_collection.count() > 0:
                st.session_state.rag_system.collection = existing_collection
                st.session_state.chroma_count = existing_collection.count()
                status_text.text("Using existing ChromaDB collection...")
                progress_bar.progress(80)
            else:
                raise Exception("Empty collection")
        except Exception as e:
            # Collection doesn't exist or is empty, create new one
            status_text.text("Creating new ChromaDB collection...")
            progress_bar.progress(60)
            st.session_state.rag_system.create_new_chromadb()
            st.session_state.chroma_count = st.session_state.rag_system.collection.count()
            progress_bar.progress(80)

        status_text.text("Finalizing system initialization...")
        progress_bar.progress(100)

        st.session_state.initialized = True
        st.session_state.embedding_model = getattr(st.session_state.rag_system, 'embedding_model_name', 'all-mpnet-base-v2')

        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()

        st.success(f"✅ Improved RAG system ready! {st.session_state.chroma_count:,} samples loaded with {st.session_state.embedding_model} embeddings")

    except Exception as e:
        st.error(f"❌ System initialization failed: {str(e)}")
        st.error("Please check that all required files are in place")
        st.session_state.rag_system = None
        st.session_state.initialized = False

def process_query(query):
    """Process a user query using the improved RAG system"""
    if not st.session_state.rag_system:
        return {"error": "RAG system not ready"}

    try:
        start_time = time.time()
        # Use the improved comprehensive query method
        result = st.session_state.rag_system.simple_query(query)
        processing_time = time.time() - start_time

        response = {
            "query": query,
            "processing_time": processing_time,
            "best_match_id": result.get("best_match_id", "unknown"),
            "similarity": result.get("similarity", 0.0),
            "matched_sample": result.get("matched_sample", {}),
            "llm_response": result.get("llm_response", ""),
            "sql_executed": result.get("sql_executed", False),
            "sql": result.get("sql", ""),
            "sql_data": result.get("sql_data", []),
            "visualization_created": result.get("visualization_created", False),
            "plot_type": result.get("plot_type", ""),
            "plot_html": result.get("plot_html", "")
        }
        return response
    except Exception as e:
        return {"error": f"Processing failed: {str(e)}", "traceback": traceback.format_exc()}

def display_data_table(data, page=0, page_size=10):
    """Display a paginated data table"""
    if not data or len(data) == 0:
        st.info("No data returned")
        return

    start_idx = page * page_size
    end_idx = min(start_idx + page_size, len(data))

    # Convert to DataFrame for display
    df = pd.DataFrame(data[start_idx:end_idx])
    st.dataframe(df)

    # Show pagination info
    st.write(f"Showing rows {start_idx + 1} to {end_idx} of {len(data)}")

    # Pagination controls
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if st.button("Previous Page", disabled=page == 0):
            st.session_state.data_page = max(0, page - 1)
            st.rerun()
    with col2:
        st.write(f"Page {page + 1}")
    with col3:
        if st.button("Next Page", disabled=end_idx >= len(data)):
            st.session_state.data_page = page + 1
            st.rerun()

def create_enhanced_float_map():
    """Create enhanced interactive map with filtering controls"""
    if not st.session_state.get('initialized', False) or not st.session_state.rag_system:
        st.error("RAG system not initialized")
        return

    st.markdown("### Global ARGO Float Distribution Map")

    try:
        # Query to get last location of each float with measurement counts
        sql_query = """
        WITH latest_profiles AS (
            SELECT p.float_id,
                   p.profile_id,
                   p.latitude,
                   p.longitude,
                   p.profile_date,
                   ROW_NUMBER() OVER (PARTITION BY p.float_id ORDER BY p.profile_date DESC) as rn
            FROM profiles p
            WHERE p.latitude IS NOT NULL
            AND p.longitude IS NOT NULL
            AND p.latitude BETWEEN -90 AND 90
            AND p.longitude BETWEEN -180 AND 180
        ),
        float_measurements AS (
            SELECT lp.float_id,
                   lp.latitude,
                   lp.longitude,
                   lp.profile_date,
                   COUNT(m.measurement_id) as measurement_count
            FROM latest_profiles lp
            LEFT JOIN measurements m ON lp.profile_id = m.profile_id
            WHERE lp.rn = 1
            GROUP BY lp.float_id, lp.latitude, lp.longitude, lp.profile_date
        )
        SELECT * FROM float_measurements
        ORDER BY float_id
        LIMIT 1000
        """

        # Execute query
        with st.spinner("Loading ARGO float locations..."):
            rag_system = st.session_state.rag_system
            if hasattr(rag_system, 'dataframes') and rag_system.dataframes:
                # Use the improved SQL execution method
                sql_data = rag_system.execute_sql_query(sql_query)

                if not sql_data.empty:
                    # Get only the last location for each float
                    latest_locations = sql_data.groupby('float_id').first().reset_index()

                    st.success(f"Found {len(latest_locations)} ARGO floats")

                    # Display map info
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Floats", len(latest_locations))
                    with col2:
                        total_measurements = latest_locations['measurement_count'].sum()
                        st.metric("Total Measurements", f"{total_measurements:,}")
                    with col3:
                        avg_measurements = latest_locations['measurement_count'].mean()
                        st.metric("Avg Measurements", f"{avg_measurements:.0f}")
                    with col4:
                        st.metric("Data Source", "Improved RAG")

                    # Calculate map center
                    center_lat = latest_locations['latitude'].mean()
                    center_lon = latest_locations['longitude'].mean()

                    # Create folium map with satellite as the default basemap
                    m = folium.Map(
                        location=[center_lat, center_lon],
                        zoom_start=3,
                        width='100%',
                        height=600,
                        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                        attr='Esri'
                    )

                    # Alternative base layers
                    folium.TileLayer(
                        tiles='OpenStreetMap',
                        name='Streets',
                        overlay=False,
                        control=True
                    ).add_to(m)
                    folium.TileLayer(
                        tiles='CartoDB positron',
                        name='Positron',
                        overlay=False,
                        control=True
                    ).add_to(m)

                    # Create color mapping for measurement count
                    max_measurements = latest_locations['measurement_count'].max()
                    min_measurements = latest_locations['measurement_count'].min()

                    # Add markers for each float
                    for idx, row in latest_locations.iterrows():
                        # Color based on measurement count
                        measurement_ratio = (row['measurement_count'] - min_measurements) / max(1, (max_measurements - min_measurements))

                        if measurement_ratio > 0.7:
                            color = '#ffd700'  # Gold
                        elif measurement_ratio > 0.4:
                            color = '#ffa500'  # Orange
                        else:
                            color = '#87ceeb'  # Sky blue

                        # Create popup text
                        popup_text = f"""
                        <div style="font-family: Arial, sans-serif; width: 250px;">
                            <h4 style="color: #2E8B57; margin: 0;">🌊 ARGO Float</h4>
                            <hr style="margin: 5px 0;">
                            <b>Float ID:</b> {row['float_id']}<br>
                            <b>Last Position:</b><br>
                            &nbsp;&nbsp;📍 {row['latitude']:.3f}°N, {row['longitude']:.3f}°E<br>
                            <b>Last Profile:</b> {row['profile_date']}<br>
                            <b>Measurements:</b> {row['measurement_count']:,} records<br>
                            <br>
                            <small style="color: gray;">Powered by Improved RAG</small>
                        </div>
                        """

                        # Enhanced circular markers
                        folium.CircleMarker(
                            location=[row['latitude'], row['longitude']],
                            radius=8,
                            popup=folium.Popup(popup_text, max_width=300),
                            tooltip=f"Float {row['float_id']} | {row['measurement_count']} measurements",
                            color='#ff8c00',
                            weight=3,
                            fillColor='#ffd700',
                            fillOpacity=0.85,
                            opacity=1.0
                        ).add_to(m)

                    # Add layer control
                    folium.LayerControl().add_to(m)

                    # Display the map
                    map_data = st_folium(m, width=900, height=600, returned_objects=["last_clicked"])

                    # Handle map clicks
                    if map_data['last_clicked']:
                        clicked_lat = map_data['last_clicked']['lat']
                        clicked_lng = map_data['last_clicked']['lng']
                        st.info(f"Clicked location: {clicked_lat:.4f}°N, {clicked_lng:.4f}°E")

                    # Show data table
                    with st.expander("Float Location Data"):
                        st.dataframe(latest_locations, use_container_width=True)

                else:
                    st.warning("No ARGO floats found in the database.")
            else:
                st.error("Database not properly initialized")

    except Exception as e:
        st.error(f"Error creating map: {str(e)}")
        st.error(f"Traceback: {traceback.format_exc()}")

def create_scientific_sidebar():
    """Create advanced scientific sidebar"""
    with st.sidebar:
        st.markdown("# ARGO Scientific Dashboard")
        st.markdown("*Powered by Improved RAG System*")
        st.markdown("---")

        # System Status Panel
        st.subheader("System Status")
        if st.session_state.get('initialized', False) and st.session_state.rag_system:
            st.metric("System Status", "Operational", delta="Enhanced RAG Ready")
            st.metric("Data Sources", f"{st.session_state.get('chroma_count', 0):,} samples")
            st.metric("AI Model", st.session_state.get('embedding_model', 'all-mpnet-base-v2'))
            st.metric("Analysis Engine", "Groq LLM", delta="Improved Generation")

            st.progress(1.0, text="Enhanced System Operational")

            # Additional technical details
            with st.expander("Technical Details"):
                st.write("**ChromaDB Status:**", "Enhanced Collection")
                st.write("**Embedding Model:**", "all-mpnet-base-v2 (Improved)")
                st.write("**SQL Engine:**", "SQLite with Pandas")
                st.write("**Parquet Files:**", "Loaded")
                st.write("**Semantic Search:**", "Enhanced Operational")
        else:
            st.error("System Offline")
            st.progress(0.0, text="Initializing...")

        st.markdown("---")

        # Quick Analysis Presets
        st.subheader("Quick Analysis")

        preset_queries = {
            "Enhanced Temperature Analysis": "Show me enhanced temperature vs depth profiles",
            "Advanced Salinity Distribution": "Create advanced salinity heatmap by region",
            "Smart Ocean Analysis": "Analyze temperature gradients with improved AI",
            "Comprehensive Float Stats": "Show detailed ARGO float deployment statistics",
            "AI-Powered Regional Analysis": "Compare temperature anomalies using enhanced AI"
        }

        for preset_name, preset_query in preset_queries.items():
            if st.button(preset_name, use_container_width=True):
                st.session_state.preset_query = preset_query
                st.rerun()

        st.markdown("---")
        st.info("🚀 **Enhanced Features:**\n- Better embeddings (all-mpnet-base-v2)\n- Improved SQL generation\n- Enhanced ChromaDB\n- Advanced AI analysis")

def main():
    """Main Enhanced Scientific Dashboard Application"""
    st.set_page_config(
        page_title="Enhanced ARGO Scientific Dashboard",
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Enhanced styling
    st.markdown("""
    <style>
        .main .block-container {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 20px;
            padding: 2rem;
            margin-top: 1rem;
        }
        h1, h2, h3 {
            color: #ffffff !important;
        }
        .stMetric {
            background: rgba(255,255,255,0.1);
            padding: 1rem;
            border-radius: 10px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Enhanced header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                padding: 2rem; border-radius: 20px; margin-bottom: 2rem;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);">
        <h1 style="color: white; margin: 0; font-size: 2.8rem;">
            🌊 Enhanced ARGO Scientific Dashboard
        </h1>
        <p style="color: #e0f7fa; margin: 0; font-size: 1.2rem;">
            Advanced RAG-powered analysis with improved AI • Enhanced embeddings • Better SQL generation
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Create scientific sidebar
    create_scientific_sidebar()

    # Initialize the improved system
    if not st.session_state.get('initialized', False):
        with st.container():
            initialize_improved_rag()
    elif st.session_state.rag_system is None:
        with st.spinner("🔄 Reconnecting to enhanced databases..."):
            initialize_improved_rag()

    # Check system status
    if not st.session_state.get('initialized', False) or st.session_state.rag_system is None:
        st.error("🔴 **Enhanced System Offline** - Please wait for initialization")
        if st.button("🔄 Force Restart Enhanced System"):
            st.session_state.initialized = False
            st.rerun()
        return

    st.markdown("---")

    # Main Layout: Map (left) + Query Interface (right)
    main_col1, main_col2 = st.columns([3, 2])

    with main_col1:
        # Enhanced Interactive Map
        create_enhanced_float_map()

    with main_col2:
        # Enhanced Query Interface
        st.markdown("### Enhanced Scientific Query Interface")

        # Check for preset query
        preset_query = st.session_state.get('preset_query', '')
        if preset_query:
            st.session_state.preset_query = ''  # Clear after using

        # Query input
        query = st.text_area(
            "Enhanced Scientific Query",
            value=preset_query,
            height=130,
            placeholder="Examples:\n• Enhanced temperature analysis in the North Atlantic\n• Advanced salinity profiles with AI insights\n• Smart ocean warming trend analysis\n• AI-powered float trajectory analysis",
            help="Enter natural language queries - now with enhanced AI analysis",
            key="enhanced_query_input"
        )

        # Buttons
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        with btn_col1:
            submit_btn = st.button("🚀 Enhanced Analyze", type="primary", use_container_width=True)
        with btn_col2:
            clear_btn = st.button("Clear Results", use_container_width=True,
                                disabled=st.session_state.query_results is None)
        with btn_col3:
            examples_btn = st.button("Enhanced Examples", use_container_width=True)

        # Button actions
        if examples_btn:
            st.session_state.show_examples = not st.session_state.get('show_examples', False)
        if clear_btn:
            st.session_state.query_results = None
            st.session_state.data_page = 0
            st.rerun()

        # Show enhanced examples
        if st.session_state.get('show_examples', False):
            with st.expander("Enhanced Scientific Queries", expanded=True):
                enhanced_examples = {
                    "🌡️ Advanced Temperature Analysis": [
                        "Enhanced temperature vs depth with AI insights",
                        "Smart temperature anomaly detection in Pacific",
                        "AI-powered thermal structure analysis"
                    ],
                    "🧂 Enhanced Salinity Studies": [
                        "Advanced salinity distribution with improved algorithms",
                        "Smart halocline detection and analysis",
                        "AI-enhanced water mass identification"
                    ],
                    "🗺️ Intelligent Geographic Analysis": [
                        "Smart ARGO float trajectory optimization",
                        "AI-powered ocean basin comparison",
                        "Enhanced upwelling zone analysis"
                    ]
                }

                for category, examples in enhanced_examples.items():
                    st.write(f"**{category}**")
                    for example in examples:
                        if st.button(f"🚀 {example}", key=example):
                            st.session_state.preset_query = example
                            st.rerun()

        # Process query with enhanced system
        if submit_btn and query:
            with st.spinner("🚀 Processing with enhanced AI and improved embeddings..."):
                result = process_query(query)
                st.session_state.query_results = result
                st.session_state.data_page = 0
                st.rerun()

        # Enhanced Results Display
        if st.session_state.query_results:
            result = st.session_state.query_results

            st.markdown("---")
            st.markdown("## 🚀 Enhanced Analysis Results")

            # Enhanced metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                processing_time = result['processing_time']
                st.metric("Processing Time", f"{processing_time:.2f}s",
                         delta="Enhanced Speed")
            with col2:
                data_count = len(result.get('sql_data', []))
                st.metric("Data Points", f"{data_count:,}",
                         delta="Rich Dataset")
            with col3:
                similarity = result.get('similarity', 0)
                st.metric("AI Match Quality", f"{similarity:.3f}",
                         delta="Enhanced Accuracy")
            with col4:
                st.metric("System", "Enhanced RAG",
                         delta="Improved Performance")

            # Enhanced tabs
            tab1, tab2, tab3 = st.tabs([
                "🤖 Enhanced AI Analysis",
                "📊 Advanced Data View",
                "🔧 Technical Details"
            ])

            with tab1:
                st.markdown("### 🚀 Enhanced AI-Powered Analysis")
                if result.get('llm_response'):
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                               padding: 1.5rem; border-radius: 10px; color: white;">
                        <h4>🤖 Enhanced Scientific Interpretation</h4>
                        <p style="margin-bottom: 0; line-height: 1.6;">{result['llm_response']}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Show enhanced matching details
                    st.markdown("#### 🎯 Enhanced Semantic Matching")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Best Match ID:**", result.get('best_match_id', 'N/A'))
                        st.write("**Similarity Score:**", f"{result.get('similarity', 0):.4f}")
                    with col2:
                        st.write("**Enhanced Model:**", "all-mpnet-base-v2")
                        st.write("**Processing Mode:**", "Enhanced RAG")
                else:
                    st.info("🔄 Enhanced AI analysis in progress...")

            with tab2:
                st.markdown("### 📊 Enhanced Data Analysis")
                if result.get('sql_data'):
                    df = pd.DataFrame(result['sql_data'])

                    # Enhanced data overview
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Records", len(df))
                    with col2:
                        st.metric("Parameters", len(df.columns))
                    with col3:
                        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
                        st.metric("Numeric Variables", len(numeric_cols))

                    # Enhanced data display
                    st.dataframe(df, use_container_width=True, height=400)

                    # Enhanced download
                    csv = df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Enhanced Results",
                        csv,
                        f"enhanced_argo_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        "text/csv",
                        use_container_width=True
                    )
                else:
                    st.info("📊 No data retrieved for enhanced analysis")

            with tab3:
                st.markdown("### 🔧 Enhanced Technical Details")

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 🎯 Enhanced Matching")
                    st.write("**Embedding Model:**", "all-mpnet-base-v2 (Improved)")
                    st.write("**Similarity Score:**", f"{result.get('similarity', 0):.4f}")
                    st.write("**Processing Time:**", f"{result.get('processing_time', 0):.3f}s")

                with col2:
                    st.markdown("#### ⚙️ Enhanced Operations")
                    st.write("**SQL Generation:**", "Enhanced" if result.get('sql_executed') else "Failed")
                    st.write("**Data Retrieval:**", f"{len(result.get('sql_data', []))} records")
                    st.write("**System Mode:**", "Enhanced RAG Active")

                # Enhanced SQL display
                if result.get('sql_executed') and result.get('sql'):
                    st.markdown("#### 🗃️ Enhanced Generated SQL")
                    st.code(result['sql'], language='sql')

if __name__ == "__main__":
    main()