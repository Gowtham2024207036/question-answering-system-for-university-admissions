import json
from pathlib import Path
from typing import Dict, List, Any
import logging
import re

from hybrid_retrieval import HybridRetrieval
from user_context_manager import UserContextManager
from cutoff_integration import CutoffManager
from local_llm_client import LocalLLMClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CompleteTNEASystem:
    def __init__(self, workspace: str, cutoff_file: str = "tnea_merged_data.json", llm_url: str = "http://localhost:1234"):
        self.workspace = Path(workspace)
        
        # Initialize all components
        self.hybrid_retrieval = HybridRetrieval(workspace)
        self.context_manager = UserContextManager(self.workspace / "user_contexts.json")
        self.llm_client = LocalLLMClient(llm_url)
        
        # Initialize cutoff manager with your actual file
        self.cutoff_manager = None
        cutoff_path = Path(cutoff_file)
        if cutoff_path.exists():
            try:
                self.cutoff_manager = CutoffManager(str(cutoff_path))
                logger.info(f"Loaded cutoff data: {len(self.cutoff_manager.cutoff_data)} colleges")
            except Exception as e:
                logger.warning(f"Failed to load cutoff data: {e}")
                self.cutoff_manager = None
        else:
            logger.warning(f" Cutoff file not found: {cutoff_path}")
        
        # Track system status
        self.chromadb_ready = False
        self.llm_ready = False
        self.cutoff_ready = self.cutoff_manager is not None
        
        self.initialize_systems()
    
    def initialize_systems(self):
        """Initialize all systems with fallbacks"""
        logger.info("Initializing Complete QA System...")
        
        # Initialize ChromaDB
        try:
            self.chromadb_ready = self.hybrid_retrieval.initialize_hybrid_system()
            if self.chromadb_ready:
                logger.info("ChromaDB initialized")
        except Exception as e:
            logger.warning(f"ChromaDB initialization failed: {e}")
        
        # Initialize LLM
        self.llm_ready = self.llm_client.is_available()
        if self.llm_ready:
            logger.info("Local LLM connected")
        
        logger.info(f"🎯 System ready! Components: ChromaDB:{'✅' if self.chromadb_ready else '❌'} "
                   f"LLM:{'✅' if self.llm_ready else '❌'} "
                   f"Cutoff:{'✅' if self.cutoff_ready else '❌'}")
    
    def detect_query_type(self, message: str) -> str:
        """Automatically detect what type of query this is"""
        message_lower = message.lower()
        
        # Admission chance queries
        chance_keywords = ['chance', 'admission', 'get into', 'can i get', 'cutoff', 'probability', 
                          'likely', 'possible', 'eligible', 'qualify', 'score needed', 'will i get']
        if any(keyword in message_lower for keyword in chance_keywords):
            return "chance"
        
        # Document queries
        doc_keywords = ['document', 'certificate', 'required', 'submit', 'bring', 'verification', 
                       'proof', 'what to bring', 'papers', 'documents needed']
        if any(keyword in message_lower for keyword in doc_keywords):
            return "document"
        
        # Date queries
        date_keywords = ['date', 'schedule', 'when', 'time', 'deadline', 'last date', 'registration', 'counseling date']
        if any(keyword in message_lower for keyword in date_keywords):
            return "dates"
        
        # College/course queries
        college_keywords = ['college', 'university', 'institute', 'anna', 'ceg', 'mit', 'psg', 'srm', 'cit']
        course_keywords = ['syllabus', 'curriculum', 'course', 'subject', 'semester', 'credit', 'lab', 'program structure', 'branch', 'department']
        if any(keyword in message_lower for keyword in college_keywords + course_keywords):
            return "college_info"
        
        # Marks/category queries (profile setup)
        marks_keywords = ['maths', 'physics', 'chemistry', 'marks', 'score', 'category', 'oc', 'bc', 'mbc', 'sc', 'st', 'i have', 'my marks']
        if any(keyword in message_lower for keyword in marks_keywords):
            return "profile"
        
        return "general"
    
    def _filter_valid_documents(self, documents: List[Dict], query: str = "") -> List[Dict]:
        """Filter out empty or irrelevant documents"""
        valid_docs = []
        query_terms = [term for term in query.lower().split() if len(term) > 3]
        
        for doc in documents:
            text = doc.get('text', '').strip()
            # Only count documents with meaningful content
            if text and len(text) > 50:
                text_lower = text.lower()
                
                # Calculate relevance score
                relevance_score = 0
                if query_terms:
                    relevance_score = sum(1 for term in query_terms if term in text_lower)
                
                # Include if relevant to query or contains common educational terms
                if (relevance_score > 0 or 
                    any(keyword in text_lower for keyword in [
                        'syllabus', 'curriculum', 'course', 'subject', 'semester',
                        'document', 'certificate', 'required', 'date', 'schedule',
                        'admission', 'counseling', 'engineering', 'college', 'university'
                    ])):
                    valid_docs.append(doc)
        
        logger.info(f"📊 Document filtering: {len(documents)} retrieved -> {len(valid_docs)} valid")
        return valid_docs
    
    def process_message(self, user_id: str, message: str) -> Dict[str, Any]:
        """Process message with automatic query type detection"""
        
        # Start session if new user
        if user_id not in self.context_manager.active_sessions:
            self.context_manager.start_session(user_id)
        
        # Extract user context
        self.context_manager.extract_from_conversation(user_id, message, "Processing...")
        user_profile = self.context_manager.active_sessions[user_id]['profile']
        
        # Detect query type
        query_type = self.detect_query_type(message)
        logger.info(f" Detected query type: {query_type}")
        
        # Route to appropriate handler
        if query_type == "chance" and self.cutoff_ready:
            return self._handle_chance_query(message, user_profile, user_id)
        elif query_type == "document" and self.chromadb_ready:
            return self._handle_document_query(message, user_profile, user_id)
        elif query_type == "dates" and self.chromadb_ready:
            return self._handle_dates_query(message, user_profile, user_id)
        elif query_type == "college_info" and self.chromadb_ready:
            return self._handle_college_query(message, user_profile, user_id)
        elif query_type == "profile":
            return self._handle_profile_query(message, user_profile, user_id)
        else:
            return self._handle_general_query(message, user_profile, user_id)
    
    def _handle_chance_query(self, message: str, user_profile, user_id: str) -> Dict[str, Any]:
        """Handle admission chance queries using cutoff data"""
        user_cutoff = self._calculate_user_cutoff(user_profile.marks)
        category = user_profile.category if user_profile.category != "Unknown" else "OC"
        
        if user_cutoff == 0:
            return {
                'answer': "I can help you check admission chances! Please first tell me your marks in Maths, Physics, and Chemistry, and your reservation category.\n\nExample: 'I have 95 in maths, 90 in physics, 85 in chemistry, BC category'",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'chance',
                'needs_info': 'marks'
            }
        
        # Extract college and course names from query
        mentioned_colleges = self.cutoff_manager.find_college(message)
        
        if mentioned_colleges:
            # Specific college query
            responses = []
            for college in mentioned_colleges[:3]:
                prediction = self.cutoff_manager.predict_admission_chance(
                    user_cutoff, college['college_name'], category, college.get('department', '')
                )
                responses.append({
                    'college': college['college_name'],
                    'department': college.get('department', ''),
                    'code': college.get('counselling_code', ''),
                    'prediction': prediction
                })
            
            if self.llm_ready:
                answer = self._generate_llm_chance_response(message, responses, user_cutoff, category)
            else:
                answer = self._format_chance_response(responses, user_cutoff, category)
                
        else:
            # General chance query - find suitable colleges
            preferred_branches = user_profile.preferred_branches
            suitable = self.cutoff_manager.find_suitable_colleges(user_cutoff, category, preferred_branches)
            
            if self.llm_ready:
                answer = self._generate_llm_suitable_response(message, suitable, user_cutoff, category, preferred_branches)
            else:
                answer = self._format_suitable_response(suitable, user_cutoff, category, preferred_branches)
        
        return {
            'answer': answer,
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'chance',
            'cutoff_used': user_cutoff,
            'sources_used': 0,  # Chance queries use cutoff data, not documents
            'documents_used': 0
        }
    
    def _handle_document_query(self, message: str, user_profile, user_id: str) -> Dict[str, Any]:
        """Handle document-related queries using ChromaDB"""
        profile_dict = self._profile_to_dict(user_profile)
        retrieved_docs = self.hybrid_retrieval.hybrid_search(query=message, user_context=profile_dict, k=5)
        
        # Count valid documents
        valid_docs = self._filter_valid_documents(retrieved_docs, message)
        actual_used_count = len(valid_docs)
        
        if self.llm_ready and valid_docs:
            prompt = self._build_document_prompt(message, valid_docs, user_profile)
            answer = self.llm_client.generate_response(prompt)
        elif valid_docs:
            answer = self._format_documents(valid_docs)
        else:
            # Fallback: Search with broader terms
            broader_docs = self.hybrid_retrieval.hybrid_search(
                query="documents required certificates verification", 
                user_context=profile_dict, 
                k=3
            )
            valid_broader_docs = self._filter_valid_documents(broader_docs, "documents")
            actual_broader_count = len(valid_broader_docs)
            
            if valid_broader_docs:
                if self.llm_ready:
                    prompt = self._build_document_prompt(message, valid_broader_docs, user_profile)
                    answer = self.llm_client.generate_response(prompt)
                else:
                    answer = self._format_documents(valid_broader_docs)
                actual_used_count = actual_broader_count
            else:
                answer = "I couldn't find specific document requirements in the available information. Please check the official TNEA website for the most current document requirements."
                actual_used_count = 0
        
        return {
            'answer': answer,
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'document',
            'sources_used': actual_used_count,
            'documents_used': actual_used_count,
            'documents_retrieved': len(retrieved_docs)
        }
    
    def _handle_dates_query(self, message: str, user_profile, user_id: str) -> Dict[str, Any]:
        """Handle date-related queries using ChromaDB"""
        profile_dict = self._profile_to_dict(user_profile)
        retrieved_docs = self.hybrid_retrieval.hybrid_search(query=message, user_context=profile_dict, k=5)
        
        # Count valid documents
        valid_docs = self._filter_valid_documents(retrieved_docs, message)
        actual_used_count = len(valid_docs)
        
        if self.llm_ready and valid_docs:
            prompt = self._build_dates_prompt(message, valid_docs, user_profile)
            answer = self.llm_client.generate_response(prompt)
        elif valid_docs:
            answer = self._format_dates(valid_docs)
        else:
            # Fallback: Search with broader terms
            broader_docs = self.hybrid_retrieval.hybrid_search(
                query="schedule dates registration counseling important deadlines", 
                user_context=profile_dict, 
                k=3
            )
            valid_broader_docs = self._filter_valid_documents(broader_docs, "dates")
            actual_broader_count = len(valid_broader_docs)
            
            if valid_broader_docs:
                if self.llm_ready:
                    prompt = self._build_dates_prompt(message, valid_broader_docs, user_profile)
                    answer = self.llm_client.generate_response(prompt)
                else:
                    answer = self._format_dates(valid_broader_docs)
                actual_used_count = actual_broader_count
            else:
                answer = "I couldn't find specific date information in the available documents. Please check the official TNEA website for the current schedule."
                actual_used_count = 0
        
        return {
            'answer': answer,
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'dates',
            'sources_used': actual_used_count,
            'documents_used': actual_used_count,
            'documents_retrieved': len(retrieved_docs)
        }
    
    def _handle_college_query(self, message: str, user_profile, user_id: str) -> Dict[str, Any]:
        """Handle college/course information queries using ChromaDB"""
        profile_dict = self._profile_to_dict(user_profile)
        
        # Enhanced search for college/course information
        search_query = message
        if any(keyword in message.lower() for keyword in ['syllabus', 'curriculum']):
            search_query = f"{message} syllabus curriculum course structure program"
        
        retrieved_docs = self.hybrid_retrieval.hybrid_search(
            query=search_query, 
            user_context=profile_dict, 
            k=6
        )
        
        # Count valid documents
        valid_docs = self._filter_valid_documents(retrieved_docs, message)
        actual_used_count = len(valid_docs)
        
        if valid_docs:
            if self.llm_ready:
                prompt = self._build_college_info_prompt(message, valid_docs, user_profile)
                answer = self.llm_client.generate_response(prompt)
            else:
                answer = self._format_college_docs(valid_docs)
            
            return {
                'answer': answer,
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'college_info', 
                'source': 'documents',
                'sources_used': actual_used_count,
                'documents_used': actual_used_count,
                'documents_retrieved': len(retrieved_docs)
            }
        else:
            # Fallback: Try broader search
            broader_docs = self.hybrid_retrieval.hybrid_search(
                query="engineering courses programs branches departments", 
                user_context=profile_dict, 
                k=3
            )
            valid_broader_docs = self._filter_valid_documents(broader_docs, "engineering")
            actual_broader_count = len(valid_broader_docs)
            
            if valid_broader_docs:
                if self.llm_ready:
                    prompt = self._build_college_info_prompt(message, valid_broader_docs, user_profile)
                    answer = self.llm_client.generate_response(prompt)
                else:
                    answer = self._format_college_docs(valid_broader_docs)
                
                return {
                    'answer': answer,
                    'user_profile': self.context_manager.get_profile_summary(user_id),
                    'query_type': 'college_info',
                    'source': 'documents',
                    'sources_used': actual_broader_count,
                    'documents_used': actual_broader_count,
                    'documents_retrieved': len(broader_docs)
                }
            else:
                return {
                    'answer': "I couldn't find specific information about that in the available documents. You might want to check the official TNEA website or college websites for detailed information.",
                    'user_profile': self.context_manager.get_profile_summary(user_id),
                    'query_type': 'college_info',
                    'source': 'fallback',
                    'sources_used': 0,
                    'documents_used': 0,
                    'documents_retrieved': 0
                }
    
    def _handle_profile_query(self, message: str, user_profile, user_id: str) -> Dict[str, Any]:
        """Handle profile setup queries"""
        profile_summary = self.context_manager.get_profile_summary(user_id)
        
        if profile_summary != "No profile information":
            answer = f"Got it! I've updated your profile: {profile_summary}\n\nHow can I help you with this information?"
        else:
            answer = "Please provide your marks in Maths, Physics, Chemistry and your reservation category (OC/BC/MBC/SC/ST) so I can give you personalized advice.\n\nExample: 'I have 95 in maths, 90 in physics, 85 in chemistry, BC category'"
        
        return {
            'answer': answer,
            'user_profile': profile_summary,
            'query_type': 'profile',
            'sources_used': 0,
            'documents_used': 0
        }
    
    def _handle_general_query(self, message: str, user_profile, user_id: str) -> Dict[str, Any]:
        """Handle general TNEA queries using ChromaDB"""
        profile_dict = self._profile_to_dict(user_profile)
        
        # Try ChromaDB first
        retrieved_docs = []
        if self.chromadb_ready:
            retrieved_docs = self.hybrid_retrieval.hybrid_search(query=message, user_context=profile_dict, k=5)
        
        # Count valid documents
        valid_docs = self._filter_valid_documents(retrieved_docs, message)
        actual_used_count = len(valid_docs)
        
        # Use LLM if available
        if self.llm_ready:
            if valid_docs:
                prompt = self._build_general_prompt(message, valid_docs, user_profile)
            else:
                prompt = self._build_fallback_prompt(message, user_profile)
            
            answer = self.llm_client.generate_response(prompt)
        else:
            if valid_docs:
                answer = self._format_general_docs(valid_docs)
            else:
                answer = "I'm here to help with TNEA admissions! You can ask me about admission chances, required documents, important dates, or specific college information. Please provide your marks and category for personalized advice."
        
        return {
            'answer': answer,
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'general',
            'sources_used': actual_used_count,
            'documents_used': actual_used_count,
            'documents_retrieved': len(retrieved_docs)
        }
    
    # Response formatting methods
    def _generate_llm_chance_response(self, query: str, responses: List[Dict], user_cutoff: float, category: str) -> str:
        colleges_info = "\n".join([f"- {r['college']} ({r['department']}): {r['prediction']['message']}" for r in responses])
        prompt = f"""The user asked: "{query}"

Based on TNEA cutoff data:
- User Cutoff: {user_cutoff}/200
- Category: {category}

College Predictions:
{colleges_info}

Provide a natural, helpful response summarizing the admission chances. Be encouraging but realistic. Include practical advice about what they can do next."""
        return self.llm_client.generate_response(prompt)
    
    def _format_chance_response(self, responses: List[Dict], user_cutoff: float, category: str) -> str:
        answer = f"🎓 **Admission Chances Analysis**\n\n"
        answer += f"*Your Profile: {category} category, {user_cutoff}/200 cutoff*\n\n"
        
        for i, resp in enumerate(responses, 1):
            pred = resp['prediction']
            answer += f"{i}. **{resp['college']}**\n"
            answer += f" {resp['department']}\n"
            answer += f" {pred['message']}\n"
            answer += f" Chance: {pred['chance'].replace('_', ' ').title()}\n\n"
        
        answer += "*Note: Based on previous year cutoffs. Actual cutoffs may vary.*"
        return answer
    
    def _generate_llm_suitable_response(self, message: str, suitable: List[Dict], user_cutoff: float, category: str, branches: List[str]) -> str:
        suitable_info = "\n".join([f"- {s['college']} ({s['department']}): Required {s['required_cutoff']}, Your score +{s['difference']:.1f}" for s in suitable[:5]])
        prompt = f"""The user asked: "{message}"

Based on TNEA cutoff data:
- User Cutoff: {user_cutoff}/200  
- Category: {category}
- Preferred Branches: {', '.join(branches) if branches else 'Any'}

Suitable Colleges (where you have good chances):
{suitable_info}

Provide a helpful response suggesting these colleges and giving practical advice."""
        return self.llm_client.generate_response(prompt)
    
    def _format_suitable_response(self, suitable: List[Dict], user_cutoff: float, category: str, branches: List[str]) -> str:
        if not suitable:
            return f"With your {user_cutoff}/200 cutoff in {category} category, I couldn't find suitable colleges in the current data. Please check the official TNEA website for more options."
        
        answer = f"**Suitable Colleges for You**\n\n"
        answer += f"*Based on: {category} category, {user_cutoff}/200 cutoff"
        if branches:
            answer += f", Preferred: {', '.join(branches)}"
        answer += "*\n\n"
        
        for i, college in enumerate(suitable[:5], 1):
            answer += f"{i}. **{college['college']}**\n"
            answer += f" {college['department']}\n"
            answer += f" Required: {college['required_cutoff']} | Your score: +{college['difference']:.1f}\n"
            answer += f" Chance: {college['chance'].title()}\n\n"
        
        answer += f"📊 Found {len(suitable)} suitable options in total."
        return answer
    
    def _build_document_prompt(self, query: str, docs: List[Dict], user_profile) -> str:
        docs_text = "\n\n".join([d['text'] for d in docs[:3]])
        return f"""You are a TNEA counseling expert. Answer this document query based ONLY on the provided documents.

USER QUESTION: {query}

RELEVANT DOCUMENTS:
{docs_text}

Provide a clear, structured answer about document requirements using ONLY the information from the documents. If the documents don't contain specific information, say so."""
    
    def _build_dates_prompt(self, query: str, docs: List[Dict], user_profile) -> str:
        docs_text = "\n\n".join([d['text'] for d in docs[:3]])
        return f"""You are a TNEA counseling expert. Answer this date-related query based ONLY on the provided documents.

USER QUESTION: {query}

RELEVANT DOCUMENTS:
{docs_text}

Provide information about dates and schedules using ONLY the information from the documents. If the documents don't contain specific dates, say so."""
    
    def _build_college_info_prompt(self, query: str, docs: List[Dict], user_profile) -> str:
        docs_text = "\n\n".join([f"Document excerpt {i+1}: {doc['text']}" for i, doc in enumerate(docs[:3])])
        return f"""You are a TNEA counseling expert. Answer the question about college/course information based ONLY on the provided documents.

USER QUESTION: {query}

RELEVANT DOCUMENT EXCERPTS:
{docs_text}

Provide information using ONLY the content from the documents. If the documents don't contain the specific information requested, say so clearly."""
    
    def _build_general_prompt(self, query: str, docs: List[Dict], user_profile) -> str:
        docs_text = "\n\n".join([f"Document {i+1}: {doc['text']}" for i, doc in enumerate(docs[:3])])
        return f"""You are a TNEA counseling expert. Answer based ONLY on the provided documents.

STUDENT CONTEXT:
- Category: {user_profile.category}
- Marks: {user_profile.marks}
- Preferred Branches: {', '.join(user_profile.preferred_branches)}

RELEVANT DOCUMENTS:
{docs_text}

QUESTION: {query}

Provide accurate information using ONLY the content from the documents. If the documents don't answer the question, say so."""
    
    def _build_fallback_prompt(self, query: str, user_profile) -> str:
        return f"""You are a TNEA counseling expert. The user asked a question but no relevant documents were found.

QUESTION: {query}

Explain that you couldn't find specific information in the available documents and suggest checking official sources like the TNEA website."""
    
    def _format_documents(self, docs: List[Dict]) -> str:
        answer = "**Document Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:3], 1):
            answer += f"{i}. {doc['text'][:500]}...\n\n"
        return answer
    
    def _format_dates(self, docs: List[Dict]) -> str:
        answer = " **Date Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:3], 1):
            answer += f"{i}. {doc['text'][:400]}...\n\n"
        return answer
    
    def _format_college_docs(self, docs: List[Dict]) -> str:
        answer = "**College/Course Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:2], 1):
            answer += f"{i}. {doc['text'][:400]}...\n\n"
        return answer
    
    def _format_general_docs(self, docs: List[Dict]) -> str:
        answer = "**Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:2], 1):
            answer += f"{i}. {doc['text'][:400]}...\n\n"
        return answer
    
    def _format_college_info(self, colleges: List[Dict]) -> str:
        answer = "**College Information from Cutoff Data**\n\n"
        for i, college in enumerate(colleges[:3], 1):
            answer += f"{i}. **{college['college_name']}**\n"
            answer += f"   Department: {college.get('department', 'Not specified')}\n"
            answer += f"   Code: {college.get('counselling_code', 'N/A')}\n"
            
            cutoffs = college.get('cutoffs', {})
            if cutoffs:
                answer += f"   Cutoffs: "
                cutoff_str = []
                for cat, score in cutoffs.items():
                    if score and score != "0":
                        cutoff_str.append(f"{cat}: {score}")
                answer += ", ".join(cutoff_str) + "\n"
            answer += "\n"
        return answer
    
    def _calculate_user_cutoff(self, marks: Dict) -> float:
        if not marks: return 0
        maths = marks.get('maths', 0)
        physics = marks.get('physics', 0)
        chemistry = marks.get('chemistry', 0)
        return maths + (physics / 2) + (chemistry / 2)
    
    def _profile_to_dict(self, profile) -> Dict[str, Any]:
        return {
            'category': profile.category,
            'marks': profile.marks,
            'cutoff_score': self._calculate_user_cutoff(profile.marks),
            'preferred_branches': profile.preferred_branches
        }