# run_tnea.py
#!/usr/bin/env python3
"""
TNEA Counseling System - Terminal Runner
"""

import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from complete_tnea_system import CompleteTNEASystem

def main():
    """Run the TNEA system in terminal"""
    print("🤖 TNEA Counseling System - Terminal Interface")
    print("=" * 60)
    print("Initializing system...")
    
    try:
        # Initialize the system
        system = CompleteTNEASystem("./workspace")
        print("✅ System ready!")
        
        # Start with a default user
        current_user = "student_001"
        print(f"👤 Current user: {current_user}")
        print("\n💡 Type '/help' for commands, or ask TNEA questions")
        print("   Type 'exit' or 'quit' to end")
        print("=" * 60)
        
        while True:
            try:
                # Get user input
                user_input = input(f"\n👤 {current_user} > ").strip()
                
                # Check for exit commands
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("👋 Thank you for using TNEA Counseling System!")
                    break
                
                if not user_input:
                    continue
                
                # Process the message
                result = system.process_message(current_user, user_input)
                
                # Display the response
                print(f"\n🤖 {result['answer']}")
                
                # Show additional info
                if result['user_profile'] != "No profile information":
                    print(f"📊 Profile: {result['user_profile']}")
                
                # Update current user if switched
                if result['query_type'] == 'user_switch':
                    if 'Switched to' in result['answer']:
                        # Extract new username from response
                        parts = result['answer'].split("'")
                        if len(parts) >= 2:
                            current_user = parts[1]
                            print(f"🔄 Switched to: {current_user}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Session ended by user. Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                print("💡 Try again or type '/help' for assistance")
                continue
                
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        print("💡 Make sure all dependencies are installed and workspace exists")
        sys.exit(1)

if __name__ == "__main__":
    main()