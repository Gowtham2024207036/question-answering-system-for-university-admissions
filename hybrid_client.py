# enhanced_hybrid_client.py
import json
from pathlib import Path
from typing import List, Dict, Any
import logging
from datetime import datetime

from hybrid_retrieval import HybridRetrieval
from user_context_manager import UserContextManager
from cutoff_integration import CutoffManager

logger = logging.getLogger(__name__)

class EnhancedTNEAClient:
    def __init__(self, workspace: str, cutoff_file: str):
        self.workspace = Path(workspace)
        
        # Initialize all systems
        self.hybrid_retrieval = HybridRetrieval(workspace)
        self.context_manager = UserContextManager(self.workspace / "user_contexts.json")
        self.cutoff_manager = CutoffManager(cutoff_file)
        
        # Initialize systems
        self.initialize_systems()
    
    def initialize_systems(self):
        """Initialize all systems"""
        logger.info("🚀 Initializing Enhanced TNEA Assistant...")
        
        if not self.hybrid_retrieval.initialize_hybrid_system():
            logger.error("Failed to initialize hybrid retrieval")
        
        logger.info("✅ All systems ready!")
    
    def process_message(self, user_id: str, message: str) -> Dict[str, Any]:
        """Process message with enhanced context awareness"""
        
        # Start session if new user
        if user_id not in self.context_manager.active_sessions:
            self.context_manager.start_session(user_id)
            return self.get_welcome_message(user_id)
        
        # Extract user context
        self.context_manager.extract_from_conversation(user_id, message, "Processing...")
        user_profile = self.context_manager.active_sessions[user_id]['profile']
        
        # Check if this is a college/course chance query
        chance_response = self.handle_chance_query(message, user_profile)
        if chance_response:
            return chance_response
        
        # Otherwise use hybrid retrieval
        profile_dict = self._profile_to_dict(user_profile)
        
        # Perform hybrid search
        retrieved_docs = self.hybrid_retrieval.hybrid_search(
            query=message,
            user_context=profile_dict,
            k=8
        )
        
        # Generate response
        response = self.generate_response(user_id, message, retrieved_docs, profile_dict)
        return response
    
    def handle_chance_query(self, message: str, user_profile) -> Dict[str, Any]:
        """Handle college/course admission chance queries"""
        message_lower = message.lower()
        
        # Check if this is a chance query
        chance_keywords = ['chance', 'admission', 'get into', 'can i get', 'cutoff', 'probability']
        if not any(keyword in message_lower for keyword in chance_keywords):
            return None
        
        # Extract college and course names
        college_keywords = ['college', 'university', 'institute', 'anna university', 'ceg', 'mit']
        course_keywords = ['computer science', 'cse', 'ai', 'ece', 'mechanical', 'civil', 'electrical']
        
        mentioned_colleges = []
        mentioned_courses = []
        
        # Simple extraction (you can make this more sophisticated)
        for college in self.cutoff_manager.cutoff_data:
            college_name = college.get('college_name', '').lower()
            if any(word in college_name for word in message_lower.split()):
                mentioned_colleges.append(college)
        
        for course in course_keywords:
            if course in message_lower:
                mentioned_courses.append(course)
        
        # Get user cutoff
        user_cutoff = self._calculate_user_cutoff(user_profile.marks)
        category = user_profile.category if user_profile.category != "Unknown" else "OC"
        
        if mentioned_colleges and user_cutoff > 0:
            return self._generate_chance_response(mentioned_colleges, mentioned_courses, 
                                                user_cutoff, category, user_profile)
        
        return None
    
    def _generate_chance_response(self, colleges: List[Dict], courses: List[str],
                                user_cutoff: float, category: str, user_profile) -> Dict[str, Any]:
        """Generate admission chance response"""
        
        responses = []
        
        for college in colleges[:3]:  # Limit to 3 colleges
            college_name = college.get('college_name', 'Unknown College')
            department = college.get('department', '')
            
            # If specific course mentioned, filter by course
            if courses and not any(course in department.lower() for course in courses):
                continue
            
            prediction = self.cutoff_manager.predict_admission_chance(
                user_cutoff, college_name, category, department
            )
            
            responses.append({
                'college': college_name,
                'department': department,
                'prediction': prediction,
                'code': college.get('counselling_code', '')
            })
        
        if responses:
            answer = self._format_chance_answer(responses, user_cutoff, category)
        else:
            # No specific colleges found, suggest suitable ones
            suitable = self.cutoff_manager.find_suitable_colleges(
                user_cutoff, category, user_profile.preferred_branches
            )
            answer = self._format_suitable_colleges(suitable, user_cutoff, category)
        
        return {
            'answer': answer,
            'retrieval_analysis': {'total_results': len(responses), 'method_breakdown': 'cutoff_analysis'},
            'user_context_used': True,
            'retrieved_count': len(responses),
            'user_profile': self.context_manager.get_profile_summary(user_profile.user_id)
        }
    
    def _format_chance_answer(self, responses: List[Dict], user_cutoff: float, category: str) -> str:
        """Format chance prediction answer"""
        answer = f"Based on your {user_cutoff}/200 cutoff in {category} category:\n\n"
        
        for resp in responses:
            pred = resp['prediction']
            answer += f"🎓 **{resp['college']}** - {resp['department']}\n"
            answer += f"   {pred['message']}\n"
            answer += f"   Chance: {pred['chance'].replace('_', ' ').title()}\n\n"
        
        answer += "💡 *Note: This is based on previous year cutoffs. Actual cutoffs may vary.*"
        return answer
    
    def _format_suitable_colleges(self, suitable: List[Dict], user_cutoff: float, category: str) -> str:
        """Format suitable colleges answer"""
        if not suitable:
            return f"With your {user_cutoff}/200 cutoff in {category} category, options are limited. Consider improving your marks or exploring other branches."
        
        answer = f"🎯 **Suitable colleges for {user_cutoff}/200 cutoff ({category} category):**\n\n"
        
        for i, college in enumerate(suitable[:5], 1):
            answer += f"{i}. **{college['college']}** - {college['department']}\n"
            answer += f"   Required: {college['required_cutoff']} | Your score: +{college['difference']:.1f}\n"
            answer += f"   Chance: {college['chance'].title()}\n\n"
        
        answer += f"📊 Found {len(suitable)} suitable options total."
        return answer
    
    def _calculate_user_cutoff(self, marks: Dict) -> float:
        """Calculate user cutoff from marks"""
        if not marks:
            return 0
        maths = marks.get('maths', 0)
        physics = marks.get('physics', 0)
        chemistry = marks.get('chemistry', 0)
        return maths + (physics / 2) + (chemistry / 2)
    
    def _profile_to_dict(self, profile) -> Dict[str, Any]:
        """Convert profile to dictionary"""
        return {
            'category': profile.category,
            'marks': profile.marks,
            'cutoff_score': self._calculate_user_cutoff(profile.marks),
            'preferred_branches': profile.preferred_branches,
            'preferred_locations': profile.preferred_locations
        }
    
    def generate_response(self, user_id: str, query: str, retrieved_docs: List[Dict], 
                         profile: Dict) -> Dict[str, Any]:
        """Generate response using retrieved documents"""
        if not retrieved_docs:
            # Fallback to general knowledge
            answer = "I couldn't find specific information about that in the documents. "
            answer += "Please make sure you've provided your marks and category for personalized advice."
        else:
            # Simple response generation (you can enhance this with LLM)
            answer = self._generate_simple_answer(query, retrieved_docs, profile)
        
        return {
            'answer': answer,
            'retrieval_analysis': {'total_results': len(retrieved_docs), 'method_breakdown': 'hybrid_search'},
            'user_context_used': bool(profile.get('cutoff_score', 0) > 0),
            'retrieved_count': len(retrieved_docs),
            'user_profile': self.context_manager.get_profile_summary(user_id)
        }
    
    def _generate_simple_answer(self, query: str, docs: List[Dict], profile: Dict) -> str:
        """Generate simple answer from retrieved documents"""
        # Combine top 3 documents
        combined_text = "\n\n".join([doc['text'][:500] for doc in docs[:3]])
        
        # Simple template-based response
        if 'document' in query.lower() and 'required' in query.lower():
            return f"Based on the documents, here are the required documents:\n\n{combined_text}"
        elif 'cutoff' in query.lower():
            return f"Here's information about cutoffs:\n\n{combined_text}"
        elif 'date' in query.lower():
            return f"Important dates mentioned:\n\n{combined_text}"
        else:
            return f"Here's relevant information:\n\n{combined_text}"
    
    def get_welcome_message(self, user_id: str) -> Dict[str, Any]:
        """Enhanced welcome message"""
        welcome_msg = """🎓 Welcome to TNEA Admission Predictor!

I can help you with:
• 📊 Admission chances for specific colleges/courses
• 🎯 Suitable colleges based on your cutoff
• 📝 Document requirements and procedures
• 📅 Important dates and schedules

To get started, please tell me:
• Your marks in Maths, Physics, Chemistry
• Your reservation category (OC/BC/MBC/SC/ST)
• Your preferred branches/locations

Try asking: 
'What are my chances for Computer Science at Anna University with 185 cutoff?'"""

        return {
            'answer': welcome_msg,
            'retrieval_analysis': {'total_results': 0, 'method_breakdown': 'Welcome message'},
            'user_context_used': False,
            'retrieved_count': 0,
            'user_profile': 'New user'
        }