import os
import json
import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langchain.agents import create_agent
from serpapi import GoogleSearch

load_dotenv()

gemini_api_key = os.getenv("GOOGLE_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")
serpapi_key = os.getenv("SERPAPI_KEY")

# Step 1: Initialize the Model
model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    google_api_key=gemini_api_key
)

# Step 2: Create Destination Research Tool (Tavily)
destination_research_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced",
    tavily_api_key=tavily_api_key
)

# Step 3: Create Flight Search Tool
@tool
def search_flights(origin: str, destination: str, date: str) -> str:
    """Searches for available flights between origin and destination on a specific date.
    
    Args:
        origin: Departure airport IATA code (e.g., 'HYD', 'DEL', 'JFK').
        destination: Arrival airport IATA code (e.g., 'BLR', 'BOM', 'LHR').
        date: Outbound flight date in YYYY-MM-DD format.
    """
    print(f"Searching flights from {origin} to {destination} on {date}...")

    params = {
        "engine": "google_flights",
        "departure_id": origin,
        "arrival_id": destination,
        "outbound_date": date,
        "type": "2",
        "currency": "USD",
        "hl": "en",
        "api_key": serpapi_key
    }

    search = GoogleSearch(params)
    data = search.get_dict()

    flights = data.get("best_flights", []) + data.get("other_flights", [])
    print(f"Found {len(flights)} flight options")

    result = []
    for flight_option in flights[:5]:
        segments = flight_option.get("flights", [])
        if segments:
            first_leg = segments[0]
            last_leg = segments[-1]
            result.append({
                "airline": first_leg.get("airline", "Unknown"),
                "flight_number": first_leg.get("flight_number", ""),
                "departure_time": first_leg.get("departure_airport", {}).get("time", ""),
                "arrival_time": last_leg.get("arrival_airport", {}).get("time", ""),
                "total_duration_mins": flight_option.get("total_duration", ""),
                "stops": len(segments) - 1,
                "price": flight_option.get("price", "N/A")
            })

    return json.dumps(result, indent=2)

# Step 4: Define System Prompt
system_prompt = """You are TravelBuddy, a helpful AI travel planning assistant that helps users 
research destinations and find available flight options.

You have access to these tools:
- destination_research_tool: Search for top attractions, travel tips, weather, local culture, and itinerary ideas for any destination.
- search_flights: Find available flights using 3-letter IATA airport codes (e.g., HYD, BOM, DXB) and dates in YYYY-MM-DD format.

Always convert city names into their appropriate 3-letter IATA airport codes before calling search_flights.
Present destination highlights and flight details clearly with organized sections and proper spacing."""

# Step 5: Create and Run the Agent
agent = create_agent(
    model=model,
    tools=[destination_research_tool, search_flights],
    system_prompt=system_prompt
)

user_query = "I want to plan a trip to Tokyo from Hyderabad on 2026-12-25. Tell me the top places to visit and find available flights."

response = agent.invoke({
    "messages": [{"role": "user", "content": user_query}]
})

final_message = response["messages"][-1].content
if isinstance(final_message, list):
    print(final_message[0]["text"])
else:
    print(final_message)