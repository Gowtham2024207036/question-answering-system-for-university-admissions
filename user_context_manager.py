# user_context_manager.py (FIXED MARKS EXTRACTION)
import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import logging
import re

logger = logging.getLogger(__name__)

@dataclass
class UserProfile:
    """Student's personal context"""
    user_id: str
    category: str = "Unknown"
    marks: Dict[str, float] = None
    school_type: str = ""
    preferred_branches: List[str] = None
    preferred_locations: List[str] = None
    financial_background: str = ""
    disability: bool = False
    created_at: str = ""
    last_updated: str = ""
    
    def __post_init__(self):
        if self.marks is None:
            self.marks = {}
        if self.preferred_branches is None:
            self.preferred_branches = []
        if self.preferred_locations is None:
            self.preferred_locations = []
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        self.last_updated = datetime.now().isoformat()

class UserContextManager:
    def __init__(self, storage_path: str = "user_contexts.json"):
        self.storage_path = Path(storage_path)
        self.active_sessions = {}
        self.saved_contexts = {}
        self.load_contexts()
    
    def load_contexts(self):
        """Load saved user contexts"""
        try:
            if self.storage_path.exists():
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Convert back to UserProfile objects
                    for user_id, profile_data in data.items():
                        self.saved_contexts[user_id] = UserProfile(**profile_data)
                logger.info(f"✅ Loaded {len(self.saved_contexts)} saved user contexts")
        except Exception as e:
            logger.warning(f"Could not load user contexts: {e}")
            self.saved_contexts = {}
    
    def save_contexts(self):
        """Save user contexts to file"""
        try:
            # Convert UserProfile objects to dictionaries
            save_data = {}
            for user_id, profile in self.saved_contexts.items():
                save_data[user_id] = asdict(profile)
            
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            logger.info(f"💾 Saved {len(save_data)} user contexts")
        except Exception as e:
            logger.error(f"❌ Failed to save user contexts: {e}")
    
    def start_session(self, user_id: str) -> UserProfile:
        """Start a new user session"""
        if user_id in self.saved_contexts:
            profile = self.saved_contexts[user_id]
            logger.info(f"🔄 Resumed session for user {user_id}")
        else:
            profile = UserProfile(user_id=user_id)
            self.saved_contexts[user_id] = profile
            logger.info(f"🆕 Started new session for user {user_id}")
        
        self.active_sessions[user_id] = {
            'profile': profile,
            'conversation_history': [],
            'session_start': datetime.now().isoformat(),
            'last_activity': datetime.now().isoformat()
        }
        
        return profile
    
    def update_profile(self, user_id: str, **updates):
        """Update user profile based on conversation"""
        if user_id not in self.active_sessions:
            self.start_session(user_id)
        
        profile = self.active_sessions[user_id]['profile']
        
        for key, value in updates.items():
            if hasattr(profile, key):
                if key == 'marks' and value:
                    # Ensure marks are stored as numbers
                    numeric_marks = {}
                    for subject, mark in value.items():
                        try:
                            numeric_marks[subject] = float(mark)
                        except (ValueError, TypeError):
                            numeric_marks[subject] = 0.0
                    setattr(profile, key, numeric_marks)
                    logger.info(f"📝 Updated {key} for user {user_id}: {numeric_marks}")
                else:
                    setattr(profile, key, value)
                    logger.info(f"📝 Updated {key} for user {user_id}: {value}")
        
        profile.last_updated = datetime.now().isoformat()
        self.active_sessions[user_id]['last_activity'] = datetime.now().isoformat()
        
        # Update saved contexts
        self.saved_contexts[user_id] = profile
        self.save_contexts()
    
    def extract_from_conversation(self, user_id: str, user_message: str, bot_response: str):
        """Extract user context from conversation with improved patterns"""
        if user_id not in self.active_sessions:
            self.start_session(user_id)
        
        message_lower = user_message.lower()
        profile = self.active_sessions[user_id]['profile']
        
        # Extract category with better pattern matching
        category_patterns = {
            'SC': [r'\bsc\b', r'schedule caste', r'scheduled caste'],
            'ST': [r'\bst\b', r'schedule tribe', r'scheduled tribe'],
            'BC': [r'\bbc\b', r'backward class', r'backward caste'],
            'MBC': [r'\bmbc\b', r'most backward class', r'most backward caste'],
            'OC': [r'\boc\b', r'open category', r'general category']
        }
        
        for category, patterns in category_patterns.items():
            for pattern in patterns:
                if re.search(pattern, message_lower):
                    if profile.category != category:
                        self.update_profile(user_id, category=category)
                    break
        
        # IMPROVED MARKS EXTRACTION PATTERNS
        marks_patterns = [
            # Pattern for "95 maths, 90 physics, 85 chemistry"
            (r'(\d+(?:\.\d+)?)\s*maths?\s*,?\s*(\d+(?:\.\d+)?)\s*physics?\s*,?\s*(\d+(?:\.\d+)?)\s*chem', 'multi'),
            # Pattern for "maths 95 physics 90 chemistry 85"  
            (r'maths?\s*(\d+(?:\.\d+)?)\s*physics?\s*(\d+(?:\.\d+)?)\s*chem(?:istry)?\s*(\d+(?:\.\d+)?)', 'multi'),
            # Pattern for "95 in maths, 90 in physics, 85 in chemistry"
            (r'(\d+(?:\.\d+)?)\s*in\s*maths?\s*,?\s*(\d+(?:\.\d+)?)\s*in\s*physics?\s*,?\s*(\d+(?:\.\d+)?)\s*in\s*chem', 'multi'),
            # Individual subject patterns
            (r'(\d+(?:\.\d+)?)\s*maths?', 'maths'),
            (r'(\d+(?:\.\d+)?)\s*physics?', 'physics'),
            (r'(\d+(?:\.\d+)?)\s*chem(?:istry)?', 'chemistry'),
            (r'maths?\s*(\d+(?:\.\d+)?)', 'maths'),
            (r'physics?\s*(\d+(?:\.\d+)?)', 'physics'),
            (r'chem(?:istry)?\s*(\d+(?:\.\d+)?)', 'chemistry'),
            (r'(\d+(?:\.\d+)?)\s*in\s*maths?', 'maths'),
            (r'(\d+(?:\.\d+)?)\s*in\s*physics?', 'physics'),
            (r'(\d+(?:\.\d+)?)\s*in\s*chem', 'chemistry'),
        ]
        
        current_marks = profile.marks.copy() if profile.marks else {}
        marks_updated = False
        
        for pattern, subject in marks_patterns:
            matches = re.finditer(pattern, message_lower)
            for match in matches:
                try:
                    if subject == 'multi' and len(match.groups()) == 3:
                        # Handle multi-subject pattern
                        maths_marks = float(match.group(1))
                        physics_marks = float(match.group(2))
                        chemistry_marks = float(match.group(3))
                        
                        if all(0 <= m <= 200 for m in [maths_marks, physics_marks, chemistry_marks]):
                            current_marks['maths'] = maths_marks
                            current_marks['physics'] = physics_marks
                            current_marks['chemistry'] = chemistry_marks
                            marks_updated = True
                            logger.info(f"📊 Extracted all marks: Maths={maths_marks}, Physics={physics_marks}, Chemistry={chemistry_marks}")
                    else:
                        # Handle single subject pattern
                        marks = float(match.group(1))
                        if 0 <= marks <= 200:
                            current_marks[subject] = marks
                            marks_updated = True
                            logger.info(f"📊 Extracted {subject} marks: {marks}")
                except (ValueError, IndexError) as e:
                    continue
        
        if marks_updated:
            self.update_profile(user_id, marks=current_marks)
            logger.info(f"✅ Final marks updated: {current_marks}")
        
        # Extract preferences
        branch_keywords = {
            'Computer Science': ['computer', 'cse', 'cs', 'computer science'],
            'Artificial Intelligence': ['ai', 'artificial intelligence'],
            'Data Science': ['data science', 'ds'],
            'Electronics': ['electronics', 'ece'],
            'Mechanical': ['mechanical', 'mech'],
            'Civil': ['civil'],
            'Electrical': ['electrical', 'eee']
        }
        
        current_branches = profile.preferred_branches.copy()
        branches_updated = False
        
        for branch, keywords in branch_keywords.items():
            if any(keyword in message_lower for keyword in keywords):
                if branch not in current_branches:
                    current_branches.append(branch)
                    branches_updated = True
        
        if branches_updated:
            self.update_profile(user_id, preferred_branches=current_branches)
        
        # Add to conversation history
        self.active_sessions[user_id]['conversation_history'].append({
            'user': user_message,
            'bot': bot_response,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_profile_summary(self, user_id: str) -> str:
        """Get readable profile summary with cutoff"""
        if user_id not in self.active_sessions:
            return "No profile information"
        
        profile = self.active_sessions[user_id]['profile']
        summary = []
        
        if profile.category != "Unknown":
            summary.append(f"Category: {profile.category}")
        
        if profile.marks:
            cutoff = self.calculate_cutoff(profile.marks)
            marks_str = ", ".join([f"{subj}: {mark}" for subj, mark in profile.marks.items()])
            summary.append(f"Marks: {marks_str}")
            summary.append(f"Cutoff: {cutoff}/200")
        
        if profile.preferred_branches:
            summary.append(f"Branches: {', '.join(profile.preferred_branches)}")
        
        return " | ".join(summary) if summary else "Basic profile"
    
    def calculate_cutoff(self, marks: Dict[str, float]) -> float:
        """Calculate cutoff from marks"""
        if not marks:
            return 0.0
        
        maths = marks.get('maths', 0.0)
        physics = marks.get('physics', 0.0) 
        chemistry = marks.get('chemistry', 0.0)
        
        cutoff = maths + (physics / 2) + (chemistry / 2)
        logger.info(f"📐 Calculated cutoff: {maths} + ({physics}/2) + ({chemistry}/2) = {cutoff}")
        return round(cutoff, 2)