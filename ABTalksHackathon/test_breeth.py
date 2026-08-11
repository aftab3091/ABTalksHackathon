import os
import sys
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test_breeth")


def main():
    print("=" * 60)
    print("      BREETH SDK INTEGRATION MANDATORY TEST SCRIPT")
    print("=" * 60)

    api_key = os.getenv("BREETH_API_KEY")
    if not api_key:
        print("[ERROR] BREETH_API_KEY environment variable is missing!")
        print("Please ensure BREETH_API_KEY is set in your .env file.")
        sys.exit(1)

    masked_key = f"{api_key[:7]}...{api_key[-4:]}" if len(api_key) > 12 else "***"
    print(f"[INFO] Using BREETH_API_KEY: {masked_key}")

    try:
        import breeth
        client = breeth.BreethClient(api_key=api_key)
        print("[OK] BreethClient initialized successfully.")
    except Exception as e:
        print(f"[ERROR] initializing BreethClient: {e}")
        sys.exit(1)

    sample_memory = "Breeth integration test successful"
    test_group_id = "test-integration-session"

    print("\n[INFO] 1. Writing sample memory to Breeth...")
    print(f"   Content: '{sample_memory}'")
    print(f"   Group ID: '{test_group_id}'")

    try:
        write_res = client.write(
            content=sample_memory,
            group_id=test_group_id,
            source_description="Breeth mandatory integration test script"
        )
        print(f"[OK] Write successful! Response: {write_res}")
    except Exception as e:
        print(f"[ERROR] writing memory to Breeth: {e}")
        sys.exit(1)

    print("\n[INFO] 2. Retrieving memory using semantic search...")
    query = "integration test successful"
    try:
        retrieve_res = client.retrieve(query=query, group_id=test_group_id, limit=5)
        print("[OK] Retrieval query executed successfully!")
        print(f"   Retrieve Response: {retrieve_res}")
        
        edges = getattr(retrieve_res, "edges", [])
        profile = getattr(retrieve_res, "director_profile", None)
        
        print("\n[RESULTS] Retrieved Results Summary:")
        if edges:
            for idx, edge in enumerate(edges, 1):
                print(f"   [{idx}] Fact: {getattr(edge, 'fact', edge)}")
        else:
            print("   (Note: Graphiti background indexing is processing facts/edges asynchronously)")

        if profile:
            print(f"   Profile: {profile}")

        print("\n" + "=" * 60)
        print("[SUCCESS] Breeth SDK Write & Retrieve Test Completed!")
        print("=" * 60)

    except Exception as e:
        print(f"[ERROR] retrieving memory from Breeth: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
