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
                logger.info(f"✅ Loaded cutoff data: {len(self.cutoff_manager.cutoff_data)} colleges")
            except Exception as e:
                logger.warning(f"⚠️ Failed to load cutoff data: {e}")
                self.cutoff_manager = None
        else:
            logger.warning(f"⚠️ Cutoff file not found: {cutoff_path}")
        
        # Track system status
        self.chromadb_ready = False
        self.llm_ready = False
        self.cutoff_ready = self.cutoff_manager is not None
        
        self.initialize_systems()
    
    def initialize_systems(self):
        """Initialize all systems with fallbacks"""
        logger.info("🚀 Initializing Complete TNEA System...")
        
        # Initialize ChromaDB
        try:
            self.chromadb_ready = self.hybrid_retrieval.initialize_hybrid_system()
            if self.chromadb_ready:
                logger.info("✅ ChromaDB initialized")
        except Exception as e:
            logger.warning(f"⚠️ ChromaDB initialization failed: {e}")
        
        # Initialize LLM
        self.llm_ready = self.llm_client.is_available()
        if self.llm_ready:
            logger.info("✅ Local LLM connected")
        
        logger.info(f"🎯 System ready! Components: ChromaDB:{'✅' if self.chromadb_ready else '❌'} "
                   f"LLM:{'✅' if self.llm_ready else '❌'} "
                   f"Cutoff:{'✅' if self.cutoff_ready else '❌'}")
    
    # ================================
    # USER MANAGEMENT METHODS
    # ================================
    
    def list_active_users(self) -> List[str]:
        """List all currently active users"""
        return list(self.context_manager.active_sessions.keys())
    
    def switch_user(self, current_user_id: str, new_user_id: str) -> Dict[str, Any]:
        """Switch to a different user"""
        # End current session if it exists
        if current_user_id in self.context_manager.active_sessions:
            self.context_manager.end_session(current_user_id)
        
        # Start new session
        self.context_manager.start_session(new_user_id)
        
        return {
            'success': True,
            'message': f"Switched from user '{current_user_id}' to '{new_user_id}'",
            'previous_user': current_user_id,
            'current_user': new_user_id,
            'profile': self.context_manager.get_profile_summary(new_user_id)
        }
    
    def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        """Get detailed profile for a specific user"""
        if user_id not in self.context_manager.active_sessions:
            return {'error': f"User '{user_id}' not found"}
        
        profile = self.context_manager.active_sessions[user_id]['profile']
        conversation_count = len(self.context_manager.active_sessions[user_id]['conversation_history'])
        
        return {
            'user_id': user_id,
            'category': profile.category,
            'marks': profile.marks,
            'cutoff_score': self._calculate_user_cutoff(profile.marks),
            'preferred_branches': profile.preferred_branches,
            'conversation_count': conversation_count
        }
    
    def delete_user(self, user_id: str) -> Dict[str, Any]:
        """Remove a user session"""
        if user_id in self.context_manager.active_sessions:
            self.context_manager.end_session(user_id)
            return {'success': True, 'message': f"User '{user_id}' deleted"}
        else:
            return {'error': f"User '{user_id}' not found"}
    
    def get_all_users_detailed(self) -> Dict[str, Any]:
        """Get detailed information about all users"""
        users = {}
        for user_id in self.list_active_users():
            users[user_id] = self.get_user_profile(user_id)
        return users
    
    def clear_all_users(self) -> Dict[str, Any]:
        """Clear all user sessions"""
        user_count = len(self.context_manager.active_sessions)
        self.context_manager.active_sessions.clear()
        
        # Save the cleared state
        self.context_manager._save_sessions()
        
        return {
            'success': True,
            'message': f"Cleared all {user_count} user sessions",
            'users_cleared': user_count
        }
    
    # ================================
    # COMMAND HANDLING METHODS
    # ================================
    
    def _handle_user_command(self, user_id: str, message: str) -> Dict[str, Any]:
        """Handle user switching and management commands"""
        parts = message.lower().split()
        
        if len(parts) == 1:
            # Show current user and list available users
            return self._show_user_list(user_id)
        
        elif parts[0] == '/switch' and len(parts) >= 2:
            new_user_id = parts[1]
            return self._handle_switch_user(user_id, new_user_id)
        
        elif parts[0] == '/user' and len(parts) >= 3:
            if parts[1] == 'delete':
                target_user = parts[2]
                return self._handle_delete_user(user_id, target_user)
            elif parts[1] == 'clear':
                return self._handle_clear_all_users(user_id)
            elif parts[1] == 'list':
                return self._show_user_list(user_id, detailed=True)
        
        elif parts[0] == '/help':
            return self._show_help(user_id)
        
        else:
            return {
                'answer': "❌ Unknown command. Use `/help` to see available commands.",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'user_management',
                'sources_used': 0,
                'documents_used': 0
            }
    
    def _handle_profile_command(self, user_id: str, message: str) -> Dict[str, Any]:
        """Handle profile viewing and management"""
        parts = message.lower().split()
        
        if len(parts) == 1 or (len(parts) >= 2 and parts[1] == 'view'):
            return self._show_detailed_profile(user_id)
        else:
            return {
                'answer': "❌ Unknown profile command. Use `/profile view` to see your profile.",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'profile',
                'sources_used': 0,
                'documents_used': 0
            }
    
    def _show_user_list(self, user_id: str, detailed: bool = False) -> Dict[str, Any]:
        """Show list of users"""
        active_users = self.list_active_users()
        current_profile = self.context_manager.get_profile_summary(user_id)
        
        response = f"👤 **Current User**: {user_id}\n"
        response += f"📊 **Profile**: {current_profile}\n\n"
        
        if detailed:
            response += "👥 **Detailed User List**:\n"
            for i, u in enumerate(active_users, 1):
                profile_data = self.get_user_profile(u)
                if 'error' not in profile_data:
                    response += f"{i}. **{u}**\n"
                    response += f"   🎯 Category: {profile_data['category']}\n"
                    response += f"   📊 Cutoff: {profile_data['cutoff_score']}/200\n"
                    response += f"   💬 Messages: {profile_data['conversation_count']}\n"
        else:
            response += "👥 **Active Users**:\n"
            for i, u in enumerate(active_users, 1):
                profile = self.context_manager.get_profile_summary(u)
                response += f"{i}. {u} - {profile}\n"
        
        response += "\n💡 **Available Commands**:\n"
        response += "• `/switch username` - Switch to different user\n"
        response += "• `/profile view` - Show detailed profile\n"
        response += "• `/user list` - Detailed user list\n"
        response += "• `/user delete username` - Remove a user\n"
        response += "• `/user clear` - Clear all users\n"
        response += "• `/help` - Show all commands"
        
        return {
            'answer': response,
            'user_profile': current_profile,
            'query_type': 'user_management',
            'sources_used': 0,
            'documents_used': 0
        }
    
    def _handle_switch_user(self, user_id: str, new_user_id: str) -> Dict[str, Any]:
        """Handle user switching"""
        switch_result = self.switch_user(user_id, new_user_id)
        
        if switch_result['success']:
            return {
                'answer': f"✅ {switch_result['message']}\n\n📊 New profile: {switch_result['profile']}",
                'user_profile': switch_result['profile'],
                'query_type': 'user_switch',
                'sources_used': 0,
                'documents_used': 0
            }
        else:
            return {
                'answer': f"❌ {switch_result.get('error', 'Switch failed')}",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'user_switch',
                'sources_used': 0,
                'documents_used': 0
            }
    
    def _handle_delete_user(self, user_id: str, target_user: str) -> Dict[str, Any]:
        """Handle user deletion"""
        if target_user == user_id:
            return {
                'answer': "❌ You cannot delete your own active session. Switch to another user first.",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'user_management',
                'sources_used': 0,
                'documents_used': 0
            }
        
        delete_result = self.delete_user(target_user)
        
        if delete_result['success']:
            return {
                'answer': f"✅ {delete_result['message']}",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'user_management',
                'sources_used': 0,
                'documents_used': 0
            }
        else:
            return {
                'answer': f"❌ {delete_result.get('error', 'Delete failed')}",
                'user_profile': self.context_manager.get_profile_summary(user_id),
                'query_type': 'user_management',
                'sources_used': 0,
                'documents_used': 0
            }
    
    def _handle_clear_all_users(self, user_id: str) -> Dict[str, Any]:
        """Handle clearing all users"""
        clear_result = self.clear_all_users()
        
        # Start a new session for current user after clear
        self.context_manager.start_session(user_id)
        
        return {
            'answer': f"✅ {clear_result['message']}\n\n🆕 New session started for you.",
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'user_management',
            'sources_used': 0,
            'documents_used': 0
        }
    
    def _show_detailed_profile(self, user_id: str) -> Dict[str, Any]:
        """Show detailed profile information"""
        profile_data = self.get_user_profile(user_id)
        
        if 'error' in profile_data:
            return {
                'answer': f"❌ {profile_data['error']}",
                'user_profile': "No profile",
                'query_type': 'profile',
                'sources_used': 0,
                'documents_used': 0
            }
        
        response = f"👤 **User Profile**: {user_id}\n\n"
        response += f"🎯 **Category**: {profile_data['category']}\n"
        response += f"📊 **Marks**: {profile_data['marks']}\n"
        response += f"📈 **Cutoff Score**: {profile_data['cutoff_score']}/200\n"
        response += f"🎓 **Preferred Branches**: {', '.join(profile_data['preferred_branches']) if profile_data['preferred_branches'] else 'Not specified'}\n"
        response += f"💬 **Conversations**: {profile_data['conversation_count']} messages\n\n"
        response += "💡 Update your profile by telling me your marks and category!"
        
        return {
            'answer': response,
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'profile',
            'sources_used': 0,
            'documents_used': 0
        }
    
    def _show_help(self, user_id: str) -> Dict[str, Any]:
        """Show help information"""
        help_text = """
🤖 **TNEA Counseling System - Available Commands**

👤 **User Management:**
• `/user` - Show current user and list all users
• `/user list` - Detailed user information
• `/switch <username>` - Switch to different user
• `/user delete <username>` - Remove a user
• `/user clear` - Clear all user sessions

📊 **Profile Management:**
• `/profile view` - Show your detailed profile
• Tell me your marks and category to set up profile

🎓 **TNEA Queries (just ask normally):**
• "What documents are required?"
• "What are my admission chances for CSE?"
• "When does registration start?"
• "Tell me about Anna University"
• "What is the 7.5% government quota?"

💡 **Examples:**
• "I have 95 in maths, 90 in physics, 85 in chemistry, BC category"
• "/switch student2"
• "/profile view"
• "What colleges can I get with my marks?"
        """.strip()
        
        return {
            'answer': help_text,
            'user_profile': self.context_manager.get_profile_summary(user_id),
            'query_type': 'help',
            'sources_used': 0,
            'documents_used': 0
        }
    
    # ================================
    # MAIN PROCESSING METHOD
    # ================================
    
    def process_message(self, user_id: str, message: str) -> Dict[str, Any]:
        """Process message with automatic query type detection and user management"""
        
        # Check if this is a command
        if message.startswith('/'):
            if message.lower().startswith(('/switch', '/user', '/help')):
                return self._handle_user_command(user_id, message)
            elif message.lower().startswith('/profile'):
                return self._handle_profile_command(user_id, message)
            else:
                return {
                    'answer': "❌ Unknown command. Use `/help` to see available commands.",
                    'user_profile': self.context_manager.get_profile_summary(user_id),
                    'query_type': 'command',
                    'sources_used': 0,
                    'documents_used': 0
                }
        
        # Start session if new user
        if user_id not in self.context_manager.active_sessions:
            self.context_manager.start_session(user_id)
        
        # Extract user context
        self.context_manager.extract_from_conversation(user_id, message, "Processing...")
        user_profile = self.context_manager.active_sessions[user_id]['profile']
        
        # Detect query type
        query_type = self.detect_query_type(message)
        logger.info(f"🔍 Detected query type: {query_type}")
        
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
    
    # ================================
    # QUERY TYPE DETECTION
    # ================================
    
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
    
    # ================================
    # QUERY HANDLERS (Your existing methods)
    # ================================
    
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
            'sources_used': 0,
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
            answer = f"✅ Got it! I've updated your profile: {profile_summary}\n\nHow can I help you with this information?"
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
    
    # ================================
    # UTILITY METHODS (Your existing methods)
    # ================================
    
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
            answer += f"   📚 {resp['department']}\n"
            answer += f"   📊 {pred['message']}\n"
            answer += f"   🎯 Chance: {pred['chance'].replace('_', ' ').title()}\n\n"
        
        answer += "💡 *Note: Based on previous year cutoffs. Actual cutoffs may vary.*"
        return answer
    
    def _generate_llm_suitable_response(self, message: str, suitable: List[Dict], user_cutoff: float, category: str, branches: List[str]) -> str:
        """Generate LLM response for suitable colleges"""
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
        
        answer = f"🎯 **Suitable Colleges for You**\n\n"
        answer += f"*Based on: {category} category, {user_cutoff}/200 cutoff"
        if branches:
            answer += f", Preferred: {', '.join(branches)}"
        answer += "*\n\n"
        
        for i, college in enumerate(suitable[:5], 1):
            answer += f"{i}. **{college['college']}**\n"
            answer += f"   📚 {college['department']}\n"
            answer += f"   ✅ Required: {college['required_cutoff']} | Your score: +{college['difference']:.1f}\n"
            answer += f"   🎯 Chance: {college['chance'].title()}\n\n"
        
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
        answer = "📋 **Document Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:3], 1):
            answer += f"{i}. {doc['text'][:500]}...\n\n"
        return answer
    
    def _format_dates(self, docs: List[Dict]) -> str:
        answer = "📅 **Date Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:3], 1):
            answer += f"{i}. {doc['text'][:400]}...\n\n"
        return answer
    
    def _format_college_docs(self, docs: List[Dict]) -> str:
        answer = "🏫 **College/Course Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:2], 1):
            answer += f"{i}. {doc['text'][:400]}...\n\n"
        return answer
    
    def _format_general_docs(self, docs: List[Dict]) -> str:
        answer = "📄 **Information from TNEA Documents**\n\n"
        for i, doc in enumerate(docs[:2], 1):
            answer += f"{i}. {doc['text'][:400]}...\n\n"
        return answer
    
    def _format_college_info(self, colleges: List[Dict]) -> str:
        answer = "🏫 **College Information from Cutoff Data**\n\n"
        for i, college in enumerate(colleges[:3], 1):
            answer += f"{i}. **{college['college_name']}**\n"
            answer += f"   📚 Department: {college.get('department', 'Not specified')}\n"
            answer += f"   🔢 Code: {college.get('counselling_code', 'N/A')}\n"
            
            cutoffs = college.get('cutoffs', {})
            if cutoffs:
                answer += f"   📊 Cutoffs: "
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
    
    # ================================
    # DEMO AND TESTING METHODS
    # ================================
    
    def demo_multiple_users(self):
        """Demo how to use multiple users"""
        print("🚀 TNEA System - Multiple Users Demo")
        print("=" * 50)
        
        # User 1: High scoring OC student
        print("\n👤 User: topper_student")
        result1 = self.process_message("topper_student", "I have 98 in maths, 96 in physics, 95 in chemistry, OC category")
        print(f"Profile: {result1['user_profile']}")
        
        result2 = self.process_message("topper_student", "What are my chances for Anna University CSE?")
        print(f"Answer: {result2['answer'][:100]}...")
        
        # User 2: Average BC student  
        print("\n👤 User: average_student")
        result3 = self.process_message("average_student", "I have 85 in maths, 80 in physics, 78 in chemistry, BC category")
        print(f"Profile: {result3['user_profile']}")
        
        result4 = self.process_message("average_student", "Which colleges can I get?")
        print(f"Answer: {result4['answer'][:100]}...")
        
        # Switch between users
        print("\n🔄 Switching Users...")
        result5 = self.process_message("average_student", "/user")
        print(result5['answer'])
        
        # Switch back to first user
        result6 = self.process_message("average_student", "/switch topper_student")
        print(result6['answer'])
        
        # Continue conversation with original user context
        result7 = self.process_message("topper_student", "What about government college chances?")
        print(f"Answer: {result7['answer'][:100]}...")
    
    def run_interactive_demo(self):
        """Run an interactive demo"""
        print("🤖 TNEA Counseling System - Interactive Demo")
        print("=" * 60)
        print("Available Commands:")
        print("• /user - List users")
        print("• /switch <username> - Switch user") 
        print("• /profile view - Show profile")
        print("• /help - Show all commands")
        print("• Or ask normal TNEA questions")
        print("=" * 60)
        
        current_user = "default_user"
        
        while True:
            try:
                user_input = input(f"\n👤 {current_user} > ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("👋 Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                # Process the message
                result = self.process_message(current_user, user_input)
                
                # Update current user if switched
                if result['query_type'] == 'user_switch':
                    # Extract new user from response
                    if 'Switched to' in result['answer']:
                        current_user = result['answer'].split("'")[1]
                
                print(f"🤖 {result['answer']}")
                print(f"📊 Profile: {result['user_profile']}")
                
            except KeyboardInterrupt:
                print("\n👋 Demo ended by user")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                continue



if __name__ == "__main__":
    system = CompleteTNEASystem("./workspace")
    
    # Run demo
    system.run_interactive_demo()
    