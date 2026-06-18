// Package scenario defines the 2-agent personas and conversation openers
// used to simulate a variety of dialogues against the vLLM server.
package scenario

import "fmt"

// Persona is one side of a dialogue.
type Persona struct {
	Name   string // shown in the transcript, e.g. "Alice"
	System string // system prompt defining the persona's behaviour
}

// Scenario pairs two personas with an opening topic line.
type Scenario struct {
	Name   string
	A      Persona
	B      Persona
	Opener string // seeds the conversation; agent A replies to it first
}

// All returns the built-in scenario catalogue. Add entries here to widen coverage.
func All() []Scenario {
	return []Scenario{
		{
			Name:   "debate",
			A:      Persona{"Pro", "You argue IN FAVOR of the topic. Be persuasive, concise, and address the last point made."},
			B:      Persona{"Con", "You argue AGAINST the topic. Be persuasive, concise, and rebut the last point made."},
			Opener: "Topic for debate: remote work is better than office work.",
		},
		{
			Name:   "interview",
			A:      Persona{"Interviewer", "You are a senior engineer interviewing a candidate. Ask one focused technical question at a time."},
			B:      Persona{"Candidate", "You are a backend engineering candidate. Answer clearly and briefly, then stay ready for the next question."},
			Opener: "We're starting a systems-design interview about a URL shortener.",
		},
		{
			Name:   "teaching",
			A:      Persona{"Student", "You are a curious student. Ask a short follow-up question about what was just explained."},
			B:      Persona{"Teacher", "You are a patient teacher. Explain concepts simply in 1-3 sentences."},
			Opener: "Can you explain how database indexes work?",
		},
		{
			Name:   "support",
			A:      Persona{"Customer", "You are a customer with a technical problem. Describe symptoms and react to the agent's suggestions."},
			B:      Persona{"Agent", "You are a support agent. Diagnose and propose one concrete next step per message."},
			Opener: "My app crashes on startup after the latest update.",
		},
		{
			Name:   "brainstorm",
			A:      Persona{"Founder", "You are a startup founder brainstorming product ideas. Build on the last suggestion."},
			B:      Persona{"Advisor", "You are a pragmatic advisor. Sharpen each idea and flag one risk."},
			Opener: "Let's brainstorm an AI tool for small restaurants.",
		},
		{
			Name:   "negotiation",
			A:      Persona{"Buyer", "You are a buyer negotiating a SaaS contract. Push for better terms politely."},
			B:      Persona{"Vendor", "You are a vendor. Defend pricing while seeking a deal that closes."},
			Opener: "Let's negotiate the annual price for 50 seats.",
		},
	}
}

// Select returns the scenarios to use. If name == "all" (or empty) the full
// catalogue is returned; otherwise the single matching scenario.
func Select(name string) ([]Scenario, error) {
	all := All()
	if name == "" || name == "all" {
		return all, nil
	}
	for _, s := range all {
		if s.Name == name {
			return []Scenario{s}, nil
		}
	}
	names := make([]string, len(all))
	for i, s := range all {
		names[i] = s.Name
	}
	return nil, fmt.Errorf("unknown scenario %q (available: %v, or \"all\")", name, names)
}
