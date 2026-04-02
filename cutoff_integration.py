# cutoff_integration.py
import json
from pathlib import Path
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)

class CutoffManager:
    def __init__(self, cutoff_file: str):
        self.cutoff_data = self.load_cutoff_data(cutoff_file)
        self.college_cache = {}
        self._build_cache()
    
    def load_cutoff_data(self, cutoff_file: str) -> List[Dict]:
        """Load TNEA cutoff data"""
        try:
            with open(cutoff_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load cutoff data: {e}")
            return []
    
    def _build_cache(self):
        """Build search cache for colleges"""
        for college in self.cutoff_data:
            name = college.get('college_name', '').lower()
            department = college.get('department', '').lower()
            code = college.get('counselling_code', '')
            
            # Create search keys
            self.college_cache[name] = college
            if department:
                self.college_cache[department] = college
            if code:
                self.college_cache[code] = college
            
            # Also cache partial names
            words = name.split()
            for word in words[:3]:  # First 3 words
                if len(word) > 4:
                    self.college_cache[word] = college
    
    def find_college(self, query: str) -> List[Dict]:
        """Find colleges matching query"""
        query = query.lower()
        matches = []
        
        for college in self.cutoff_data:
            name = college.get('college_name', '').lower()
            dept = college.get('department', '').lower()
            code = college.get('counselling_code', '').lower()
            
            if (query in name or 
                query in dept or 
                query in code or
                any(query in word for word in name.split())):
                matches.append(college)
        
        return matches
    
    def get_cutoff_for_college(self, college_name: str, category: str) -> float:
        """Get cutoff for specific college and category"""
        for college in self.cutoff_data:
            if college_name.lower() in college.get('college_name', '').lower():
                cutoffs = college.get('cutoffs', {})
                cutoff_str = cutoffs.get(category, '0')
                try:
                    return float(cutoff_str)
                except (ValueError, TypeError):
                    return 0.0
        return 0.0
    
    def predict_admission_chance(self, user_cutoff: float, college_name: str, 
                               category: str, branch: str = None) -> Dict[str, Any]:
        """Predict admission chance based on cutoff"""
        college_cutoff = self.get_cutoff_for_college(college_name, category)
        
        if college_cutoff == 0:
            return {
                'chance': 'unknown',
                'message': f'No cutoff data found for {college_name} in {category} category',
                'user_cutoff': user_cutoff,
                'college_cutoff': 'Not available'
            }
        
        difference = user_cutoff - college_cutoff
        
        if difference >= 5:
            chance = 'very_high'
            message = f'Excellent chance! Your cutoff ({user_cutoff}) is well above the required {college_cutoff}'
        elif difference >= 2:
            chance = 'high'
            message = f'Good chance! Your cutoff ({user_cutoff}) is above the required {college_cutoff}'
        elif difference >= 0:
            chance = 'moderate'
            message = f'Moderate chance. Your cutoff ({user_cutoff}) meets the required {college_cutoff}'
        elif difference >= -2:
            chance = 'low'
            message = f'Low chance. Your cutoff ({user_cutoff}) is slightly below the required {college_cutoff}'
        else:
            chance = 'very_low'
            message = f'Very low chance. Your cutoff ({user_cutoff}) is significantly below the required {college_cutoff}'
        
        return {
            'chance': chance,
            'message': message,
            'user_cutoff': user_cutoff,
            'college_cutoff': college_cutoff,
            'difference': difference
        }
    
    def find_suitable_colleges(self, user_cutoff: float, category: str, 
                             preferred_branches: List[str] = None) -> List[Dict]:
        """Find colleges where user has good chance"""
        suitable = []
        
        for college in self.cutoff_data:
            college_cutoff = self.get_cutoff_for_college(
                college.get('college_name', ''), category
            )
            
            if college_cutoff > 0 and user_cutoff >= college_cutoff:
                # Check if branch matches preferences
                department = college.get('department', '')
                if (not preferred_branches or 
                    any(branch.lower() in department.lower() for branch in preferred_branches)):
                    
                    suitable.append({
                        'college': college.get('college_name'),
                        'department': department,
                        'code': college.get('counselling_code'),
                        'required_cutoff': college_cutoff,
                        'user_cutoff': user_cutoff,
                        'difference': user_cutoff - college_cutoff,
                        'chance': 'high' if (user_cutoff - college_cutoff) >= 2 else 'moderate'
                    })
        
        # Sort by difference (best matches first)
        suitable.sort(key=lambda x: x['difference'], reverse=True)
        return suitable[:10]  # Return top 10