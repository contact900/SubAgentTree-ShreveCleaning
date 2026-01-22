"""
Example script to test the Commercial Cleaning Business OS API.

This script demonstrates how to interact with the API endpoints.
Make sure the API server is running before executing this script.
"""

import requests
import json

# Configuration
API_BASE_URL = "http://localhost:8000"
USER_ID = "test_user_123"

def test_health_check():
    """Test the health check endpoint."""
    print("Testing health check...")
    response = requests.get(f"{API_BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_save_memory():
    """Test saving a memory."""
    print("Testing save memory...")
    data = {
        "user_id": USER_ID,
        "content": "Client X prefers eco-friendly soap and dislikes bleach",
        "metadata": {
            "client_id": "X",
            "category": "preference",
            "importance": "high"
        }
    }
    response = requests.post(f"{API_BASE_URL}/memory/save", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()
    return response.json().get("memory_id")

def test_recall_memory():
    """Test recalling memories."""
    print("Testing recall memory...")
    params = {
        "user_id": USER_ID,
        "query": "What does Client X prefer?",
        "limit": 5
    }
    response = requests.get(f"{API_BASE_URL}/memory/recall", params=params)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_chat_marketing():
    """Test chat endpoint with a marketing question."""
    print("Testing chat - Marketing question...")
    data = {
        "user_id": USER_ID,
        "message": "I need help creating a marketing strategy for my commercial cleaning business in Fayetteville. What should I focus on?"
    }
    response = requests.post(f"{API_BASE_URL}/chat", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()
    return response.json().get("thread_id")

def test_chat_finance():
    """Test chat endpoint with a finance question."""
    print("Testing chat - Finance question...")
    data = {
        "user_id": USER_ID,
        "message": "How should I track expenses for my cleaning supplies? I need to understand my cost per job."
    }
    response = requests.post(f"{API_BASE_URL}/chat", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_chat_with_memory(thread_id: str):
    """Test chat with memory recall (using existing thread)."""
    print("Testing chat with memory recall...")
    data = {
        "user_id": USER_ID,
        "message": "What cleaning products should I use for Client X?",
        "thread_id": thread_id
    }
    response = requests.post(f"{API_BASE_URL}/chat", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

if __name__ == "__main__":
    print("=" * 60)
    print("Commercial Cleaning Business OS - API Test Script")
    print("=" * 60)
    print()
    
    try:
        # Run tests
        test_health_check()
        memory_id = test_save_memory()
        test_recall_memory()
        thread_id = test_chat_marketing()
        test_chat_finance()
        test_chat_with_memory(thread_id)
        
        print("=" * 60)
        print("All tests completed!")
        print("=" * 60)
    
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the API server.")
        print("Make sure the server is running: uvicorn src.api.main:app --reload")
    except Exception as e:
        print(f"Error: {str(e)}")
