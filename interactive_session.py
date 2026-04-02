from main import CompleteTNEASystem

def main():
    print("Starting the QA System...")
    client = CompleteTNEASystem('./workspace', 'tnea_merged_data.json')
    
    print("\n" + ""*60)
    print("University Admissions Question Answering system")
    print("")
    print("I can help you with ALL engineering branches:")
    print("• Computer Science, IT, AI, Data Science")
    print("• Electronics, Electrical, Mechanical, Civil") 
    print("• Chemical, Biotechnology, Automobile")
    print("• And many more engineering courses!")
    print("="*60)
    print("Type 'quit' to exit\n")
    
    user_id = "user1"
    
    while True:
        try:
            query = input("🎓 You: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                print("Thank you for using our system! Hope it helped you")
                break
            
            response = client.process_message(user_id, query)
            
            print(f"\n💡 Assistant: {response['answer']}")
            print(f"   [Query type: {response.get('query_type', 'general')}]")
            if 'cutoff_used' in response:
                print(f"   [Using cutoff: {response['cutoff_used']}/200]")
            if 'source' in response:
                print(f"   [Source: {response['source']}]")
            if 'documents_used' in response:
                print(f"   [Documents used: {response['documents_used']}]")
            if 'documents_retrieved' in response:
                print(f"   [Documents retrieved: {response['documents_retrieved']}]")
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()