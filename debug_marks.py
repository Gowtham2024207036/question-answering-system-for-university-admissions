from user_context_manager import UserContextManager

def test_fixed_marks():
    manager = UserContextManager()
    
    test_messages = [
        "I have 95 maths, 90 physics, 85 chemistry, BC category",
        "My marks are maths 100 physics 95, chemistry 85",
        "95 in maths, 90 in physics, 85 in chemistry",
        "maths 95 physics 90 chemistry 85 BC category",
        "I scored 95 in maths 90 in physics 85 in chemistry"
    ]
    
    for message in test_messages:
        print(f"\n🧪 Testing: '{message}'")
        manager.start_session('test_user')
        manager.extract_from_conversation('test_user', message, "test")
        
        profile = manager.active_sessions['test_user']['profile']
        print(f"✅ Extracted marks: {profile.marks}")
        print(f"✅ Category: {profile.category}")
        
        cutoff = manager.calculate_cutoff(profile.marks)
        print(f"✅ Calculated cutoff: {cutoff}/200")

if __name__ == "__main__":
    test_fixed_marks()