# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""
Curated logistics & port-industry knowledge base.

Every entry has:
  term        canonical name
  cat         category (used for distractors in multiple-choice evals and for corpus articles)
  defn        one-sentence definition (no leading article, lower-case start, no final period)
  aliases     optional alternative names / abbreviations
  facts       optional list of (train_question, eval_question, short_answer, statement)
              - train_question is used in finetuning data
              - eval_question is a held-out paraphrase used ONLY in evals
              - statement is the declarative form used in the pretraining corpus

The pretraining corpus, SFT data and eval sets are all generated from this file.
"""

KB = []


def E(term, cat, defn, aliases=None, facts=None):
    KB.append(dict(term=term, cat=cat, defn=defn, aliases=aliases or [], facts=facts or []))


# ---------------------------------------------------------------- containers
C = "containers"
E(
    "TEU",
    C,
    "the Twenty-foot Equivalent Unit, the standard unit for measuring container capacity based on the volume of a 20-foot container",
    facts=[
        (
            "What does TEU stand for?",
            "TEU is the abbreviation of what?",
            "Twenty-foot Equivalent Unit",
            "TEU stands for Twenty-foot Equivalent Unit.",
        ),
        (
            "How many TEU is a 40-foot container?",
            "A forty-foot container counts as how many TEU?",
            "2 TEU",
            "A 40-foot container equals 2 TEU.",
        ),
        (
            "How many TEU is a 20-foot container?",
            "A twenty-foot box is counted as how many TEU?",
            "1 TEU",
            "A 20-foot container equals 1 TEU.",
        ),
    ],
)
E(
    "FEU",
    C,
    "the Forty-foot Equivalent Unit, a capacity measure equal to one 40-foot container or two TEU",
    facts=[
        (
            "What does FEU stand for?",
            "FEU is short for what?",
            "Forty-foot Equivalent Unit",
            "FEU stands for Forty-foot Equivalent Unit.",
        )
    ],
)
E(
    "dry container",
    C,
    "a general-purpose enclosed steel box used for cargo that does not need temperature control",
    aliases=["general purpose container", "dry van"],
)
E(
    "reefer container",
    C,
    "a refrigerated container with a built-in cooling unit that keeps perishable cargo at a controlled temperature",
    aliases=["reefer"],
    facts=[
        (
            "What does a reefer container need while it is in the terminal yard?",
            "In the yard, what must a reefer be connected to?",
            "electrical power",
            "A reefer container must be plugged into electrical power while it is in the terminal yard.",
        ),
        (
            "What type of cargo is a reefer container used for?",
            "Reefers are typically used to carry what kind of goods?",
            "perishable cargo",
            "Reefer containers are used for perishable cargo such as fruit, meat, fish and pharmaceuticals.",
        ),
    ],
)
E(
    "high cube container",
    C,
    "a container that is 9 feet 6 inches tall, one foot taller than a standard container",
    aliases=["HC container"],
    facts=[
        (
            "How tall is a high cube container?",
            "What is the height of a high cube box?",
            "9 feet 6 inches",
            "A high cube container is 9 feet 6 inches tall.",
        ),
        (
            "How tall is a standard dry container?",
            "What is the height of a standard (non high cube) container?",
            "8 feet 6 inches",
            "A standard dry container is 8 feet 6 inches tall.",
        ),
    ],
)
E(
    "open top container",
    C,
    "a container with a removable tarpaulin roof so that tall cargo can be loaded from above by crane",
)
E(
    "flat rack container",
    C,
    "a container with end walls but no side walls or roof, used for heavy or oversized cargo such as machinery",
    aliases=["flat rack"],
)
E(
    "tank container",
    C,
    "a cylindrical tank mounted in a steel frame of container dimensions, used to carry bulk liquids, gases or powders",
    aliases=["ISO tank"],
)
E(
    "container number",
    C,
    "the unique identification code of a container defined by ISO 6346, made of an owner code, an equipment category letter, a serial number and a check digit",
    facts=[
        (
            "How many characters does a container number have?",
            "A container ID under ISO 6346 contains how many characters?",
            "11",
            "A container number has 11 characters: 4 letters and 7 digits.",
        ),
        (
            "What is the last digit of a container number called?",
            "The final digit of an ISO container number is known as what?",
            "check digit",
            "The last digit of a container number is the check digit.",
        ),
        (
            "Which standard defines container numbers?",
            "Container identification codes follow which ISO standard?",
            "ISO 6346",
            "Container numbers are defined by the ISO 6346 standard.",
        ),
        (
            "What does the letter U mean in the fourth position of a container number?",
            "In a container code, the equipment category letter U indicates what?",
            "freight container",
            "The equipment category letter U in a container number means a freight container.",
        ),
    ],
)
E(
    "tare weight",
    C,
    "the weight of an empty container including all its fittings",
    facts=[
        (
            "What is the tare weight of a container?",
            "Tare weight refers to the weight of what?",
            "the empty container",
            "Tare weight is the weight of the empty container.",
        )
    ],
)
E(
    "payload",
    C,
    "the maximum weight of cargo a container can carry, equal to its maximum gross weight minus its tare weight",
    facts=[
        (
            "How is container payload calculated?",
            "Payload equals maximum gross weight minus what?",
            "maximum gross weight minus tare weight",
            "Container payload is the maximum gross weight minus the tare weight.",
        )
    ],
)
E(
    "VGM",
    C,
    "the Verified Gross Mass, the total weight of a packed container that the shipper must declare before it is loaded on a vessel",
    aliases=["Verified Gross Mass"],
    facts=[
        (
            "What does VGM stand for?",
            "VGM is the abbreviation for what?",
            "Verified Gross Mass",
            "VGM stands for Verified Gross Mass.",
        ),
        (
            "Which convention requires the VGM declaration?",
            "The VGM rule comes from which international convention?",
            "SOLAS",
            "The VGM requirement comes from the SOLAS convention.",
        ),
        (
            "Who is responsible for declaring the VGM?",
            "Which party must provide the VGM of a container?",
            "the shipper",
            "The shipper is responsible for declaring the VGM of a packed container.",
        ),
    ],
)
E(
    "FCL",
    C,
    "Full Container Load, a shipment in which one shipper's cargo uses an entire container",
    aliases=["Full Container Load"],
    facts=[
        (
            "What does FCL stand for?",
            "FCL is short for what?",
            "Full Container Load",
            "FCL stands for Full Container Load.",
        )
    ],
)
E(
    "LCL",
    C,
    "Less than Container Load, a shipment too small to fill a container, so it is consolidated with cargo from other shippers",
    aliases=["Less than Container Load"],
    facts=[
        (
            "What does LCL stand for?",
            "LCL is the abbreviation of what?",
            "Less than Container Load",
            "LCL stands for Less than Container Load.",
        )
    ],
)
E(
    "container freight station",
    C,
    "a facility where LCL cargo from several shippers is consolidated into containers or deconsolidated after arrival",
    aliases=["CFS"],
    facts=[
        (
            "What does CFS stand for in shipping?",
            "In container logistics, CFS means what?",
            "Container Freight Station",
            "CFS stands for Container Freight Station.",
        )
    ],
)
E(
    "inland container depot",
    C,
    "an inland dry port with customs facilities where containers are handled, stored and cleared away from the seaport",
    aliases=["ICD", "dry port"],
    facts=[
        (
            "What does ICD stand for?",
            "ICD is short for what in logistics?",
            "Inland Container Depot",
            "ICD stands for Inland Container Depot.",
        )
    ],
)
E(
    "stuffing",
    C,
    "the process of loading cargo into a container",
    aliases=["container stuffing"],
    facts=[
        (
            "What is the opposite of stuffing a container?",
            "Unloading cargo from a container is called what?",
            "destuffing",
            "The opposite of stuffing is destuffing, also called stripping.",
        )
    ],
)
E("destuffing", C, "the process of unloading cargo from a container, also called stripping")
E(
    "container seal",
    C,
    "a numbered high-security bolt seal fixed on container doors to show that the container has not been opened in transit",
    facts=[
        (
            "Which ISO standard covers high-security container seals?",
            "High-security bolt seals must meet which ISO standard?",
            "ISO 17712",
            "High-security container seals must meet ISO 17712.",
        )
    ],
)
E(
    "empty repositioning",
    C,
    "the movement of empty containers from locations with a surplus to locations where they are needed",
    aliases=["empty container repositioning"],
)
E(
    "SOC container",
    C,
    "a Shipper Owned Container, a container owned or leased by the shipper rather than the carrier",
    facts=[
        (
            "What does SOC stand for in container shipping?",
            "SOC container means what?",
            "Shipper Owned Container",
            "SOC stands for Shipper Owned Container.",
        )
    ],
)
E("COC container", C, "a Carrier Owned Container, a container supplied by the shipping line")

# ---------------------------------------------------------------- documents
D = "documents"
E(
    "bill of lading",
    D,
    "a document issued by the carrier that acknowledges receipt of the goods, evidences the contract of carriage and acts as a document of title",
    aliases=["B/L", "BL"],
    facts=[
        (
            "What are the three functions of a bill of lading?",
            "A bill of lading serves which three purposes?",
            "receipt for goods, evidence of contract of carriage and document of title",
            "A bill of lading has three functions: receipt for goods, evidence of the contract of carriage and document of title.",
        ),
        (
            "Who issues the bill of lading?",
            "Which party issues a B/L?",
            "the carrier",
            "The bill of lading is issued by the carrier or its agent.",
        ),
    ],
)
E("house bill of lading", D, "a bill of lading issued by a freight forwarder or NVOCC to the shipper", aliases=["HBL"])
E(
    "master bill of lading",
    D,
    "a bill of lading issued by the shipping line to the freight forwarder or NVOCC",
    aliases=["MBL"],
)
E(
    "sea waybill",
    D,
    "a non-negotiable transport document that is not a document of title, so the consignee can collect the goods without presenting an original",
    facts=[
        (
            "Is a sea waybill a document of title?",
            "Can a sea waybill be used as a document of title?",
            "no",
            "A sea waybill is not a document of title.",
        )
    ],
)
E(
    "telex release",
    D,
    "a release of cargo at destination without original bills of lading because the originals were surrendered to the carrier at origin",
)
E(
    "cargo manifest",
    D,
    "a list of all cargo carried on a vessel that is submitted to customs before arrival",
    aliases=["manifest"],
)
E(
    "commercial invoice",
    D,
    "the seller's bill to the buyer showing the description and value of goods, used by customs to assess duty",
)
E("packing list", D, "a document listing the packages in a shipment with their contents, weights, dimensions and marks")
E(
    "certificate of origin",
    D,
    "a document certifying the country in which goods were produced, used to determine tariffs and trade preferences",
)
E(
    "delivery order",
    D,
    "a document issued by the carrier or its agent authorising the terminal to release cargo to the consignee",
    aliases=["DO"],
)
E(
    "letter of credit",
    D,
    "a bank's guarantee to pay the seller once documents that comply with the agreed terms are presented",
    aliases=["L/C"],
)
E(
    "dangerous goods declaration",
    D,
    "a document in which the shipper declares hazardous cargo with its UN number, class and packing group",
)
E("booking confirmation", D, "a document from the carrier confirming space reserved on a vessel for a shipment")
E(
    "arrival notice",
    D,
    "a notice sent by the carrier to the consignee informing them that the shipment will arrive soon",
)
E(
    "BAPLIE",
    D,
    "the EDIFACT message that describes the bay plan, showing the stowage position of every container on a vessel",
    facts=[
        (
            "Which EDI message is used to exchange a vessel bay plan?",
            "The bay plan is exchanged using which EDIFACT message?",
            "BAPLIE",
            "The vessel bay plan is exchanged with the BAPLIE message.",
        )
    ],
)
E(
    "CODECO",
    D,
    "the EDIFACT message that reports containers gated in or gated out of a terminal or depot",
    facts=[
        (
            "Which EDI message reports container gate-in and gate-out?",
            "Gate movements are reported with which EDIFACT message?",
            "CODECO",
            "Container gate-in and gate-out are reported with the CODECO message.",
        )
    ],
)
E(
    "COARRI",
    D,
    "the EDIFACT message that reports containers discharged from or loaded onto a vessel",
    facts=[
        (
            "Which EDI message reports containers discharged and loaded?",
            "The discharge and load report uses which EDIFACT message?",
            "COARRI",
            "Containers discharged and loaded are reported with the COARRI message.",
        )
    ],
)
E(
    "COPRAR",
    D,
    "the EDIFACT message a shipping line sends to the terminal with the list of containers to load or discharge",
)

# ---------------------------------------------------------------- incoterms
I = "incoterms"
E(
    "Incoterms",
    I,
    "the set of standard trade terms published by the International Chamber of Commerce that define the responsibilities of buyers and sellers for delivery, costs and risk",
    facts=[
        (
            "Who publishes the Incoterms rules?",
            "Which organisation issues Incoterms?",
            "International Chamber of Commerce",
            "The Incoterms rules are published by the International Chamber of Commerce (ICC).",
        ),
        (
            "How many rules are in Incoterms 2020?",
            "Incoterms 2020 contains how many trade terms?",
            "11",
            "Incoterms 2020 contains 11 rules.",
        ),
        (
            "Which Incoterms rules can only be used for sea and inland waterway transport?",
            "Which four Incoterms are for sea and inland waterway only?",
            "FAS, FOB, CFR and CIF",
            "FAS, FOB, CFR and CIF are used only for sea and inland waterway transport.",
        ),
    ],
)
E(
    "EXW",
    I,
    "Ex Works, an Incoterm under which the seller makes the goods available at its own premises and the buyer bears all costs and risks from there",
    aliases=["Ex Works"],
    facts=[
        (
            "Which Incoterm places the minimum obligation on the seller?",
            "Under which Incoterm does the seller have the least responsibility?",
            "EXW",
            "EXW places the minimum obligation on the seller.",
        )
    ],
)
E(
    "FCA",
    I,
    "Free Carrier, an Incoterm under which the seller delivers the goods, cleared for export, to the carrier named by the buyer",
    aliases=["Free Carrier"],
)
E(
    "FAS",
    I,
    "Free Alongside Ship, an Incoterm under which the seller delivers the goods alongside the vessel at the named port of shipment",
    aliases=["Free Alongside Ship"],
)
E(
    "FOB",
    I,
    "Free On Board, an Incoterm under which risk passes to the buyer when the goods are on board the vessel at the port of shipment",
    aliases=["Free On Board"],
    facts=[
        (
            "Under FOB, when does risk pass to the buyer?",
            "With FOB terms, at what point does the buyer take on the risk?",
            "when the goods are on board the vessel",
            "Under FOB, risk passes to the buyer when the goods are on board the vessel.",
        ),
        (
            "What does FOB stand for?",
            "FOB is the abbreviation of what?",
            "Free On Board",
            "FOB stands for Free On Board.",
        ),
    ],
)
E(
    "CFR",
    I,
    "Cost and Freight, an Incoterm under which the seller pays freight to the destination port but risk passes when goods are on board at origin",
    aliases=["Cost and Freight"],
)
E(
    "CIF",
    I,
    "Cost, Insurance and Freight, an Incoterm under which the seller pays freight and minimum insurance to the destination port while risk passes on board at origin",
    aliases=["Cost Insurance and Freight"],
    facts=[
        (
            "What does CIF stand for?",
            "CIF is short for what?",
            "Cost, Insurance and Freight",
            "CIF stands for Cost, Insurance and Freight.",
        ),
        (
            "Under CIF, who pays for marine insurance?",
            "With CIF terms, which party arranges the insurance?",
            "the seller",
            "Under CIF, the seller pays for marine insurance.",
        ),
    ],
)
E(
    "CPT",
    I,
    "Carriage Paid To, an Incoterm under which the seller pays carriage to the named destination but risk passes when goods are handed to the first carrier",
    aliases=["Carriage Paid To"],
)
E(
    "CIP",
    I,
    "Carriage and Insurance Paid To, an Incoterm like CPT where the seller must also buy insurance with broad cover",
    aliases=["Carriage and Insurance Paid To"],
)
E(
    "DAP",
    I,
    "Delivered at Place, an Incoterm under which the seller delivers when the goods are ready for unloading at the named destination",
    aliases=["Delivered at Place"],
)
E(
    "DPU",
    I,
    "Delivered at Place Unloaded, the only Incoterm under which the seller must unload the goods at the destination",
    aliases=["Delivered at Place Unloaded"],
    facts=[
        (
            "Which Incoterm requires the seller to unload the goods at destination?",
            "Under which Incoterm is the seller responsible for unloading at the destination?",
            "DPU",
            "DPU is the only Incoterm that requires the seller to unload the goods at destination.",
        ),
        (
            "Which Incoterm replaced DAT in Incoterms 2020?",
            "In Incoterms 2020, DAT was renamed to what?",
            "DPU",
            "In Incoterms 2020, DAT was replaced by DPU.",
        ),
    ],
)
E(
    "DDP",
    I,
    "Delivered Duty Paid, an Incoterm under which the seller bears all costs and risks including import duties until the goods reach the buyer",
    aliases=["Delivered Duty Paid"],
    facts=[
        (
            "Which Incoterm places the maximum obligation on the seller?",
            "Under which Incoterm does the seller take on the most responsibility?",
            "DDP",
            "DDP places the maximum obligation on the seller, including import duties.",
        )
    ],
)

# ---------------------------------------------------------------- equipment
Q = "equipment"
E(
    "ship-to-shore crane",
    Q,
    "a large quay crane mounted on rails along the berth that loads and discharges containers between the vessel and the quay",
    aliases=["STS crane", "quay crane", "gantry crane"],
    facts=[
        (
            "What does STS stand for in container terminals?",
            "In terminal equipment, STS means what?",
            "Ship-to-Shore",
            "STS stands for Ship-to-Shore.",
        ),
        (
            "Which crane loads and discharges containers from a vessel?",
            "Which equipment moves containers between the ship and the quay?",
            "ship-to-shore crane",
            "Ship-to-shore cranes load and discharge containers between the vessel and the quay.",
        ),
    ],
)
E(
    "RTG",
    Q,
    "a Rubber-Tyred Gantry crane that moves on tyres across the container yard and stacks containers in blocks",
    aliases=["rubber tyred gantry crane"],
    facts=[
        (
            "What does RTG stand for?",
            "RTG is the abbreviation of what?",
            "Rubber-Tyred Gantry",
            "RTG stands for Rubber-Tyred Gantry crane.",
        )
    ],
)
E(
    "RMG",
    Q,
    "a Rail-Mounted Gantry crane that runs on fixed rails in the yard or at a rail terminal and is often automated",
    aliases=["rail mounted gantry crane", "ASC"],
    facts=[
        (
            "What does RMG stand for?",
            "RMG is short for what?",
            "Rail-Mounted Gantry",
            "RMG stands for Rail-Mounted Gantry crane.",
        )
    ],
)
E(
    "straddle carrier",
    Q,
    "a vehicle that straddles a container, lifts it and carries it between the quay and the yard, stacking it up to three or four high",
)
E(
    "reach stacker",
    Q,
    "a mobile vehicle with a telescopic boom and spreader used to lift and stack containers in smaller yards and depots",
)
E("empty container handler", Q, "a forklift designed to lift empty containers by their top or side corner castings")
E(
    "terminal tractor",
    Q,
    "a tractor unit used inside a terminal to pull container trailers between the quay and the yard",
    aliases=["yard tractor", "ITV", "prime mover"],
)
E(
    "AGV",
    Q,
    "an Automated Guided Vehicle that carries containers between the quay and the yard without a driver",
    aliases=["automated guided vehicle"],
    facts=[
        (
            "What does AGV stand for?",
            "AGV means what in an automated terminal?",
            "Automated Guided Vehicle",
            "AGV stands for Automated Guided Vehicle.",
        )
    ],
)
E(
    "spreader",
    Q,
    "the lifting attachment on a crane that locks onto the four top corner castings of a container with twistlocks",
)
E(
    "twistlock",
    Q,
    "a rotating locking device that fits into a container corner casting to secure it to a spreader, chassis or another container",
)
E(
    "lashing",
    Q,
    "the securing of containers on a vessel with rods, turnbuckles and twistlocks so they do not move at sea",
)
E("chassis", Q, "a wheeled trailer frame designed to carry a container on the road")
E(
    "mobile harbour crane",
    Q,
    "a crane on wheels or crawlers that can move along the quay and handle containers, bulk or general cargo",
    aliases=["MHC"],
)
E("hopper", Q, "a funnel-shaped structure on the quay into which a grab crane discharges dry bulk cargo")
E("grab", Q, "a clamshell bucket attached to a crane for handling dry bulk cargo such as coal, ore or grain")
E(
    "twin-lift spreader",
    Q,
    "a spreader that can lift two 20-foot containers at the same time",
    facts=[
        (
            "How many 20-foot containers does a twin-lift spreader lift at once?",
            "A twin-lift move handles how many twenty-foot containers?",
            "2",
            "A twin-lift spreader lifts two 20-foot containers at once.",
        )
    ],
)
E(
    "tandem lift",
    Q,
    "a crane move that lifts two 40-foot containers side by side, or four 20-foot containers, in one cycle",
)

# ---------------------------------------------------------------- port & terminal operations
O = "operations"
E("berth", O, "a designated place along a quay where a vessel moors for loading and discharging")
E("quay", O, "the structure along the waterfront where vessels berth and cargo is handled", aliases=["wharf"])
E("anchorage", O, "an area of water outside the port where vessels wait at anchor before berthing")
E(
    "pilotage",
    O,
    "the service of a licensed local pilot who boards a vessel to guide it safely into or out of port",
    facts=[
        (
            "Who guides a vessel safely into or out of the port?",
            "Which licensed person boards a ship to navigate it through port waters?",
            "the pilot",
            "A licensed pilot guides the vessel safely into or out of port.",
        )
    ],
)
E(
    "towage",
    O,
    "the use of tugboats to push or pull a vessel during berthing and unberthing",
    facts=[
        (
            "Which vessels assist a ship during berthing?",
            "What type of boats push and pull ships when they berth?",
            "tugboats",
            "Tugboats assist a vessel during berthing and unberthing.",
        )
    ],
)
E("mooring", O, "the securing of a vessel to the berth with mooring lines attached to bollards on the quay")
E(
    "berth planning",
    O,
    "the process of allocating berths and berthing times to arriving vessels to maximise quay utilisation",
    aliases=["berth allocation"],
)
E(
    "berth window",
    O,
    "a fixed weekly time slot agreed between a shipping line and a terminal during which the line's vessel will be berthed",
)
E(
    "vessel planning",
    O,
    "the process of deciding the stowage position of each container to be loaded so the ship stays stable and discharge is efficient",
    aliases=["stowage planning"],
)
E(
    "stowage plan",
    O,
    "a plan showing where every container or cargo item is stowed on board a vessel by bay, row and tier",
    aliases=["bay plan"],
    facts=[
        (
            "What three coordinates identify a container slot on a vessel?",
            "A container's position on a ship is given by which three values?",
            "bay, row and tier",
            "A container slot on a vessel is identified by bay, row and tier.",
        )
    ],
)
E(
    "bay",
    O,
    "a cross-section of a vessel or yard block, numbered from bow to stern, used to locate container positions",
    facts=[
        (
            "In container stowage, are 40-foot containers stowed in odd or even bays?",
            "Forty-foot containers occupy which bay numbers, odd or even?",
            "even bays",
            "In container stowage, 20-foot containers use odd bay numbers and 40-foot containers use even bay numbers.",
        )
    ],
)
E("tier", O, "the vertical layer of a container stack, counted from the bottom")
E(
    "yard planning",
    O,
    "the process of deciding where containers are stacked in the terminal yard to reduce rehandling and travel distance",
)
E("yard block", O, "a rectangular area of the container yard made of rows, bays and tiers served by yard cranes")
E(
    "rehandle",
    O,
    "an unproductive container move needed to reach a container buried under others in a stack",
    aliases=["reshuffle", "restow"],
    facts=[
        (
            "What is a rehandle in a container yard?",
            "In yard operations, what does a reshuffle mean?",
            "an unproductive move to reach a container buried under others",
            "A rehandle is an unproductive move made to reach a container buried under others.",
        )
    ],
)
E(
    "dwell time",
    O,
    "the length of time a container or cargo remains in the terminal between discharge and departure",
    facts=[
        (
            "What does container dwell time measure?",
            "Dwell time in a terminal tells you what?",
            "how long a container stays in the terminal",
            "Container dwell time measures how long a container stays in the terminal.",
        )
    ],
)
E(
    "yard utilisation",
    O,
    "the percentage of the yard's stacking capacity that is currently occupied by containers",
    aliases=["yard occupancy", "yard density"],
    facts=[
        (
            "Above what yard utilisation does terminal productivity usually start to drop?",
            "Productivity typically falls once yard occupancy exceeds roughly what level?",
            "about 80 percent",
            "Terminal productivity usually starts to drop when yard utilisation goes above about 80 percent.",
        )
    ],
)
E(
    "gate operations",
    O,
    "the processes at the terminal gate where trucks are checked in and out, documents verified and containers inspected",
)
E(
    "truck appointment system",
    O,
    "a booking system that gives trucks time slots to enter the terminal to reduce gate queues and congestion",
    aliases=["TAS", "vehicle booking system"],
)
E(
    "OCR gate",
    O,
    "an automated terminal gate that uses optical character recognition cameras to read container and truck numbers",
    facts=[
        (
            "What does OCR stand for at a terminal gate?",
            "At an automated gate, OCR means what?",
            "Optical Character Recognition",
            "OCR stands for Optical Character Recognition.",
        )
    ],
)
E(
    "transshipment",
    O,
    "the transfer of containers from one vessel to another at an intermediate port before they reach their final destination",
    aliases=["transhipment"],
)
E(
    "hub and spoke",
    O,
    "a network in which large mainline vessels call at hub ports and feeder vessels distribute cargo to smaller ports",
)
E(
    "feeder vessel",
    O,
    "a small container ship that carries containers between a hub port and smaller regional ports",
    aliases=["feeder"],
)
E("discharge", O, "the unloading of cargo or containers from a vessel")
E("loading", O, "the placing of cargo or containers on board a vessel")
E(
    "cut-off time",
    O,
    "the latest time by which export containers or documents must be delivered to the terminal to be loaded on a vessel",
    aliases=["cut-off"],
)
E(
    "rollover",
    O,
    "the situation in which cargo booked on a vessel is not loaded and is moved to a later sailing",
    aliases=["rolled cargo"],
)
E("blank sailing", O, "a scheduled vessel voyage that a shipping line cancels, usually to reduce capacity")
E("port call", O, "a visit by a vessel to a port to load or discharge cargo")
E(
    "ETA",
    O,
    "the Estimated Time of Arrival of a vessel at a port",
    aliases=["Estimated Time of Arrival"],
    facts=[
        (
            "What does ETA stand for?",
            "ETA is short for what?",
            "Estimated Time of Arrival",
            "ETA stands for Estimated Time of Arrival.",
        ),
        (
            "What does ETD stand for?",
            "ETD is short for what?",
            "Estimated Time of Departure",
            "ETD stands for Estimated Time of Departure.",
        ),
        (
            "What does ETB stand for?",
            "ETB is short for what in port operations?",
            "Estimated Time of Berthing",
            "ETB stands for Estimated Time of Berthing.",
        ),
    ],
)
E(
    "notice of readiness",
    O,
    "a notice from the master to the charterer that the vessel has arrived and is ready to load or discharge",
    aliases=["NOR"],
    facts=[
        (
            "What does NOR stand for in shipping?",
            "NOR is the abbreviation of what in chartering?",
            "Notice of Readiness",
            "NOR stands for Notice of Readiness.",
        )
    ],
)
E(
    "break bulk",
    O,
    "cargo shipped as individual pieces, bags, crates or pallets rather than in containers or in bulk",
    aliases=["breakbulk", "general cargo"],
)
E("project cargo", O, "large, heavy or complex cargo such as plant equipment that needs special planning and lifting")
E("dry bulk", O, "unpackaged solid cargo such as coal, iron ore, grain and cement shipped loose in a vessel's holds")
E("liquid bulk", O, "unpackaged liquid cargo such as crude oil, chemicals and liquefied gas shipped in tanks")
E("stevedore", O, "a company or worker that loads and unloads vessels in a port", aliases=["stevedoring"])
E("dunnage", O, "material such as timber, airbags or mats used to protect and secure cargo in a hold or container")
E("hatch cover", O, "the removable steel cover that closes the cargo hold opening on a ship's deck")
E(
    "reefer monitoring",
    O,
    "the regular checking of reefer containers in the yard to confirm they are powered and at the set temperature",
)
E(
    "out of gauge cargo",
    O,
    "cargo whose dimensions exceed the internal size of a standard container",
    aliases=["OOG cargo"],
    facts=[
        (
            "What does OOG mean in container shipping?",
            "OOG cargo stands for what?",
            "Out of Gauge",
            "OOG stands for Out of Gauge.",
        ),
    ],
)
E("lift on lift off", O, "a cargo handling method in which cranes lift cargo on and off the vessel", aliases=["LoLo"])
E(
    "roll on roll off",
    O,
    "a cargo handling method in which wheeled cargo such as cars and trucks is driven on and off the vessel",
    aliases=["RoRo"],
)

# ---------------------------------------------------------------- vessels
V = "vessels"
E(
    "container ship",
    V,
    "a cargo vessel designed to carry containers stacked in cell guides in the holds and on deck",
    aliases=["containership"],
)
E("ultra large container vessel", V, "a container ship with a capacity above about 14,500 TEU", aliases=["ULCV"])
E(
    "Panamax",
    V,
    "the largest ship size that could pass through the original Panama Canal locks",
    facts=[
        (
            "What is the maximum size of ship that fits the new Panama Canal locks called?",
            "Ships sized for the expanded Panama Canal locks are known as what?",
            "Neo-Panamax",
            "Ships sized for the expanded Panama Canal locks are called Neo-Panamax.",
        )
    ],
)
E(
    "bulk carrier",
    V,
    "a ship designed to carry unpackaged dry bulk cargo such as grain, coal or ore in its holds",
    aliases=["bulker"],
)
E("tanker", V, "a ship designed to carry liquid cargo in bulk, such as crude oil, products or chemicals")
E(
    "RoRo vessel",
    V,
    "a ship designed for wheeled cargo that is driven on and off over ramps",
    aliases=["car carrier", "PCTC"],
)
E(
    "draft",
    V,
    "the vertical distance between the waterline and the lowest point of the hull",
    aliases=["draught"],
    facts=[
        (
            "What does a vessel's draft measure?",
            "The draught of a ship is the distance between which two points?",
            "the distance from the waterline to the bottom of the hull",
            "A vessel's draft is the distance from the waterline to the bottom of the hull.",
        )
    ],
)
E("air draft", V, "the height from the waterline to the highest point of a vessel, which limits passage under bridges")
E(
    "deadweight tonnage",
    V,
    "the total weight a ship can carry, including cargo, fuel, water and stores",
    aliases=["DWT"],
    facts=[
        (
            "What does DWT stand for?",
            "DWT is the abbreviation for what?",
            "Deadweight Tonnage",
            "DWT stands for Deadweight Tonnage.",
        )
    ],
)
E(
    "gross tonnage",
    V,
    "a measure of the total internal volume of a ship, used to calculate port dues and fees",
    aliases=["GT"],
)
E(
    "LOA",
    V,
    "the Length Overall of a vessel, its maximum length from bow to stern, used for berth allocation",
    aliases=["length overall"],
    facts=[("What does LOA stand for?", "LOA is short for what?", "Length Overall", "LOA stands for Length Overall.")],
)
E(
    "IMO number",
    V,
    "a unique seven-digit number assigned to a ship that stays the same for its whole life",
    facts=[
        (
            "How many digits are in an IMO ship number?",
            "An IMO number contains how many digits?",
            "7",
            "An IMO number has seven digits.",
        )
    ],
)
E(
    "MMSI",
    V,
    "the Maritime Mobile Service Identity, a nine-digit number used to identify a ship's radio and AIS transmissions",
    facts=[
        (
            "How many digits does an MMSI number have?",
            "An MMSI is made of how many digits?",
            "9",
            "An MMSI number has nine digits.",
        )
    ],
)
E(
    "AIS",
    V,
    "the Automatic Identification System that broadcasts a ship's identity, position, course and speed",
    aliases=["Automatic Identification System"],
    facts=[
        (
            "What does AIS stand for?",
            "AIS is the abbreviation for what?",
            "Automatic Identification System",
            "AIS stands for Automatic Identification System.",
        )
    ],
)

# ---------------------------------------------------------------- charges & commercial
F = "commercial"
E(
    "demurrage",
    F,
    "a charge paid when containers stay inside the terminal beyond the free time allowed by the shipping line",
    facts=[
        (
            "Where is a container when demurrage is charged?",
            "Demurrage applies while the container is located where?",
            "inside the terminal",
            "Demurrage is charged while the container is inside the terminal after free time.",
        ),
        (
            "What is the difference between demurrage and detention?",
            "How does demurrage differ from detention?",
            "demurrage applies inside the terminal, detention applies outside the terminal",
            "Demurrage applies while the container is inside the terminal, while detention applies while it is outside the terminal.",
        ),
    ],
)
E(
    "detention",
    F,
    "a charge paid when the consignee or shipper keeps a carrier's container outside the terminal beyond the free time",
    facts=[
        (
            "Where is a container when detention is charged?",
            "Detention applies while the container is located where?",
            "outside the terminal",
            "Detention is charged while the container is outside the terminal after free time.",
        )
    ],
)
E(
    "free time",
    F,
    "the number of days a shipping line or terminal allows a container to be used or stored before charges start",
)
E(
    "storage charges",
    F,
    "fees charged by the terminal for keeping cargo or containers in the yard after the free storage period",
    aliases=["port storage"],
)
E(
    "laytime",
    F,
    "the time allowed in a charter party for loading and discharging cargo without extra payment",
    facts=[
        (
            "What is charged when laytime is exceeded?",
            "If loading takes longer than laytime, what does the charterer pay?",
            "demurrage",
            "When laytime is exceeded, the charterer pays demurrage to the shipowner.",
        ),
        (
            "What is paid to the charterer when loading finishes before laytime ends?",
            "Finishing cargo operations within laytime can earn what payment?",
            "despatch",
            "When loading finishes before laytime ends, the shipowner may pay despatch to the charterer.",
        ),
    ],
)
E(
    "THC",
    F,
    "the Terminal Handling Charge collected for handling a container at the origin or destination terminal",
    aliases=["Terminal Handling Charge"],
    facts=[
        (
            "What does THC stand for?",
            "THC is short for what in shipping?",
            "Terminal Handling Charge",
            "THC stands for Terminal Handling Charge.",
        )
    ],
)
E("port dues", F, "charges levied by the port authority on a vessel for using the port, usually based on gross tonnage")
E("wharfage", F, "a charge for cargo passing over the wharf or quay")
E(
    "BAF",
    F,
    "the Bunker Adjustment Factor, a surcharge that adjusts ocean freight for changes in fuel prices",
    aliases=["Bunker Adjustment Factor"],
    facts=[
        (
            "What does BAF stand for?",
            "BAF is the abbreviation of what?",
            "Bunker Adjustment Factor",
            "BAF stands for Bunker Adjustment Factor.",
        )
    ],
)
E(
    "CAF",
    F,
    "the Currency Adjustment Factor, a surcharge that adjusts freight for exchange rate changes",
    aliases=["Currency Adjustment Factor"],
)
E(
    "GRI",
    F,
    "a General Rate Increase announced by shipping lines to raise freight rates on a trade lane",
    aliases=["General Rate Increase"],
)
E(
    "ocean freight",
    F,
    "the charge paid to the carrier for transporting cargo by sea from the port of loading to the port of discharge",
)
E("bunker", F, "fuel used to power a ship's engines", aliases=["bunker fuel"])
E("charter party", F, "the contract between a shipowner and a charterer for the hire of a vessel")
E(
    "voyage charter",
    F,
    "a charter in which the vessel is hired for a single voyage and the owner is paid per ton of cargo or as a lump sum",
)
E(
    "time charter",
    F,
    "a charter in which the vessel is hired for a period of time and the charterer pays hire per day and pays for fuel",
)
E(
    "bareboat charter",
    F,
    "a charter in which the charterer takes over the vessel and provides its own crew, as if it were the owner",
)
E("laycan", F, "the laydays and cancelling window, the date range in which a chartered vessel must arrive for loading")
E(
    "vessel sharing agreement",
    F,
    "an agreement in which shipping lines share space on each other's vessels on a service",
    aliases=["VSA"],
)
E(
    "shipping alliance",
    F,
    "a group of container lines that cooperate by sharing vessels and services on major trade routes",
)
E("slot", F, "the space for one TEU on a container vessel")

# ---------------------------------------------------------------- parties
P = "parties"
E("shipper", P, "the party that sends goods and contracts with the carrier for their transport", aliases=["consignor"])
E("consignee", P, "the party named on the transport document to receive the goods at destination")
E("notify party", P, "the party named on the bill of lading to be informed when the shipment arrives")
E(
    "carrier",
    P,
    "the company that transports the goods and issues the transport document, such as a shipping line",
    aliases=["shipping line", "ocean carrier"],
)
E(
    "freight forwarder",
    P,
    "a company that arranges transport and related services for shippers by using carriers on their behalf",
    aliases=["forwarder"],
)
E(
    "NVOCC",
    P,
    "a Non-Vessel Operating Common Carrier, a company that issues its own bills of lading but does not operate ships",
    facts=[
        (
            "What does NVOCC stand for?",
            "NVOCC is short for what?",
            "Non-Vessel Operating Common Carrier",
            "NVOCC stands for Non-Vessel Operating Common Carrier.",
        )
    ],
)
E(
    "customs broker",
    P,
    "a licensed agent who prepares and submits customs declarations and clears goods on behalf of importers and exporters",
    aliases=["customs house agent", "CHA"],
)
E(
    "shipping agent",
    P,
    "a company that represents the shipowner in a port and arranges the vessel's port call, berth, pilots and clearance",
    aliases=["ship agent", "port agent"],
)
E("port authority", P, "the public body that owns, manages or regulates a port and its infrastructure")
E(
    "terminal operator",
    P,
    "the company that runs a container or cargo terminal and handles vessels, yard and gate operations",
)
E(
    "3PL",
    P,
    "a Third-Party Logistics provider that performs outsourced logistics services such as warehousing and transport",
    aliases=["third-party logistics"],
    facts=[
        (
            "What does 3PL stand for?",
            "3PL is short for what?",
            "Third-Party Logistics",
            "3PL stands for Third-Party Logistics.",
        )
    ],
)
E(
    "4PL",
    P,
    "a Fourth-Party Logistics provider that manages and integrates a client's entire supply chain including other 3PLs",
    aliases=["fourth-party logistics"],
)

# ---------------------------------------------------------------- regulations & customs
R = "regulation"
E(
    "SOLAS",
    R,
    "the International Convention for the Safety of Life at Sea, the main IMO treaty on ship safety",
    facts=[
        (
            "What does SOLAS stand for?",
            "SOLAS is the abbreviation of what?",
            "Safety of Life at Sea",
            "SOLAS stands for Safety of Life at Sea.",
        )
    ],
)
E(
    "MARPOL",
    R,
    "the International Convention for the Prevention of Pollution from Ships",
    facts=[
        (
            "What does MARPOL regulate?",
            "The MARPOL convention deals with what?",
            "pollution from ships",
            "MARPOL regulates the prevention of pollution from ships.",
        )
    ],
)
E(
    "ISPS Code",
    R,
    "the International Ship and Port Facility Security Code, which sets security requirements for ships and port facilities",
    facts=[
        (
            "What does ISPS stand for?",
            "ISPS is short for what?",
            "International Ship and Port Facility Security",
            "ISPS stands for International Ship and Port Facility Security.",
        )
    ],
)
E(
    "IMO",
    R,
    "the International Maritime Organization, the United Nations agency that regulates international shipping",
    facts=[
        (
            "Which UN agency regulates international shipping?",
            "International shipping rules are set by which United Nations body?",
            "IMO",
            "The International Maritime Organization (IMO) is the UN agency that regulates international shipping.",
        )
    ],
)
E(
    "IMDG Code",
    R,
    "the International Maritime Dangerous Goods Code, which governs the safe sea transport of hazardous materials",
    facts=[
        (
            "What does IMDG stand for?",
            "IMDG is the abbreviation for what?",
            "International Maritime Dangerous Goods",
            "IMDG stands for International Maritime Dangerous Goods.",
        ),
        (
            "How many hazard classes are there in the IMDG Code?",
            "The IMDG Code divides dangerous goods into how many classes?",
            "9",
            "The IMDG Code divides dangerous goods into 9 classes.",
        ),
        (
            "Which IMDG class covers explosives?",
            "Explosives belong to which dangerous goods class?",
            "Class 1",
            "IMDG Class 1 covers explosives.",
        ),
        (
            "Which IMDG class covers flammable liquids?",
            "Flammable liquids belong to which dangerous goods class?",
            "Class 3",
            "IMDG Class 3 covers flammable liquids.",
        ),
        (
            "Which IMDG class covers radioactive material?",
            "Radioactive material belongs to which dangerous goods class?",
            "Class 7",
            "IMDG Class 7 covers radioactive material.",
        ),
        (
            "Which IMDG class covers corrosive substances?",
            "Corrosives belong to which dangerous goods class?",
            "Class 8",
            "IMDG Class 8 covers corrosive substances.",
        ),
    ],
)
E(
    "UN number",
    R,
    "a four-digit number assigned by the United Nations to identify a hazardous substance in transport",
    facts=[
        (
            "How many digits does a UN number for dangerous goods have?",
            "A dangerous goods UN number is made of how many digits?",
            "4",
            "A UN number for dangerous goods has four digits.",
        )
    ],
)
E(
    "HS code",
    R,
    "the Harmonized System code, an international product classification used by customs to apply tariffs",
    aliases=["Harmonized System code", "tariff code"],
    facts=[
        (
            "How many digits of the HS code are internationally standardised?",
            "The international part of an HS code has how many digits?",
            "6",
            "The first six digits of an HS code are internationally standardised.",
        ),
        (
            "Which organisation maintains the Harmonized System?",
            "The HS nomenclature is maintained by which body?",
            "World Customs Organization",
            "The Harmonized System is maintained by the World Customs Organization (WCO).",
        ),
    ],
)
E(
    "customs clearance",
    R,
    "the process of getting goods approved by customs for import or export by submitting declarations and paying duties",
)
E("bill of entry", R, "the customs declaration an importer files to clear goods for home consumption or warehousing")
E("shipping bill", R, "the customs declaration an exporter files to get permission to export goods")
E(
    "bonded warehouse",
    R,
    "a secure warehouse where imported goods can be stored without paying duty until they are released",
    facts=[
        (
            "When is duty paid on goods in a bonded warehouse?",
            "Goods in a bonded warehouse pay duty at what point?",
            "when the goods are released",
            "Duty on goods in a bonded warehouse is paid only when the goods are released.",
        )
    ],
)
E(
    "duty drawback",
    R,
    "a refund of customs duties paid on imported materials that are later exported or used in exported products",
)
E(
    "AEO",
    R,
    "Authorised Economic Operator, a customs status for trusted traders that gives simplified and faster clearance",
    aliases=["Authorised Economic Operator"],
    facts=[
        (
            "What does AEO stand for?",
            "AEO is short for what in customs?",
            "Authorised Economic Operator",
            "AEO stands for Authorised Economic Operator.",
        )
    ],
)
E(
    "container scanning",
    R,
    "the non-intrusive inspection of containers with X-ray or gamma-ray scanners to detect contraband without opening them",
)
E(
    "Port State Control",
    R,
    "the inspection of foreign ships in a port to verify that they comply with international conventions",
    aliases=["PSC"],
)
E(
    "free trade zone",
    R,
    "a designated area where goods can be stored, processed and re-exported without customs duties",
    aliases=["FTZ", "special economic zone"],
)

# ---------------------------------------------------------------- supply chain
S = "supply chain"
E(
    "intermodal transport",
    S,
    "the movement of goods in the same loading unit, such as a container, using two or more modes without handling the cargo itself",
)
E(
    "multimodal transport",
    S,
    "transport using at least two modes under a single contract with one operator responsible for the whole journey",
)
E("drayage", S, "the short-distance trucking of containers between a port and a nearby warehouse, rail yard or depot")
E("last mile delivery", S, "the final step of delivery from a distribution centre to the end customer")
E(
    "cross docking",
    S,
    "a practice in which incoming goods are transferred directly to outgoing vehicles with little or no storage",
)
E(
    "warehouse management system",
    S,
    "software that controls warehouse operations such as receiving, put-away, picking and shipping",
    aliases=["WMS"],
    facts=[
        (
            "What does WMS stand for?",
            "WMS is the abbreviation for what?",
            "Warehouse Management System",
            "WMS stands for Warehouse Management System.",
        )
    ],
)
E(
    "terminal operating system",
    S,
    "software that plans and controls container terminal operations including vessel, yard and gate activities",
    aliases=["TOS"],
    facts=[
        (
            "What does TOS stand for in a container terminal?",
            "In port IT, TOS means what?",
            "Terminal Operating System",
            "TOS stands for Terminal Operating System.",
        )
    ],
)
E(
    "port community system",
    S,
    "an electronic platform that connects the port authority, customs, terminals, carriers and forwarders to exchange information",
    aliases=["PCS"],
)
E("cold chain", S, "a temperature-controlled supply chain for perishable goods such as food and medicines")
E(
    "FIFO",
    S,
    "First In First Out, an inventory method in which the oldest stock is used or shipped first",
    facts=[
        (
            "What does FIFO stand for?",
            "FIFO is the abbreviation of what?",
            "First In First Out",
            "FIFO stands for First In First Out.",
        )
    ],
)
E("safety stock", S, "extra inventory held to protect against uncertainty in demand or supply lead time")
E("lead time", S, "the total time between placing an order and receiving the goods")
E("pallet", S, "a flat wooden or plastic platform on which goods are stacked so they can be lifted by a forklift")
E("consolidation", S, "the combining of several small shipments into one larger shipment to reduce cost")
E(
    "reverse logistics",
    S,
    "the flow of goods from the customer back to the seller or manufacturer for return, repair or recycling",
)
E(
    "bullwhip effect",
    S,
    "the increasing swings in orders and inventory as demand signals move up the supply chain from retailer to supplier",
)
E("rail siding", S, "a short section of railway track inside a port or terminal where trains are loaded and unloaded")

# ---------------------------------------------------------------- KPIs
K = "kpis"
E(
    "crane productivity",
    K,
    "the number of container moves a quay crane performs per hour",
    aliases=["gross crane rate", "GCR"],
    facts=[
        (
            "In what unit is quay crane productivity measured?",
            "Crane productivity is usually expressed as what?",
            "moves per hour",
            "Quay crane productivity is measured in moves per hour.",
        )
    ],
)
E(
    "berth productivity",
    K,
    "the number of container moves per hour achieved on a vessel while it is at berth, across all cranes working it",
)
E(
    "vessel turnaround time",
    K,
    "the total time a vessel spends in port from arrival to departure",
    aliases=["turnaround time"],
)
E(
    "berth occupancy",
    K,
    "the percentage of time that berths are occupied by vessels",
    facts=[
        (
            "What does berth occupancy measure?",
            "Berth occupancy tells you what?",
            "the percentage of time berths are occupied by vessels",
            "Berth occupancy measures the percentage of time berths are occupied by vessels.",
        )
    ],
)
E("truck turnaround time", K, "the time a truck spends inside the terminal from gate-in to gate-out")
E(
    "schedule reliability",
    K,
    "the percentage of vessel arrivals that happen on time according to the published schedule",
)
E(
    "throughput",
    K,
    "the total volume of cargo handled by a port or terminal in a period, usually measured in TEU for containers",
    facts=[
        (
            "In what unit is container terminal throughput usually measured?",
            "Container port volumes are usually reported in what unit?",
            "TEU",
            "Container terminal throughput is usually measured in TEU.",
        )
    ],
)
E(
    "OTIF",
    K,
    "On Time In Full, a delivery performance metric showing the percentage of orders delivered on time and complete",
    facts=[
        ("What does OTIF stand for?", "OTIF is short for what?", "On Time In Full", "OTIF stands for On Time In Full.")
    ],
)
E("idle time", K, "the time when equipment such as a crane or vessel is available but not working")


CATEGORIES = sorted({e["cat"] for e in KB})

CATEGORY_TITLES = {
    "containers": "Containers and equipment types",
    "documents": "Shipping documents and EDI",
    "incoterms": "Incoterms and trade terms",
    "equipment": "Terminal handling equipment",
    "operations": "Port and terminal operations",
    "vessels": "Vessels and ship particulars",
    "commercial": "Charges, freight and chartering",
    "parties": "Parties in logistics",
    "regulation": "Regulation, safety and customs",
    "supply chain": "Supply chain and logistics",
    "kpis": "Port performance indicators",
}

if __name__ == "__main__":
    nf = sum(len(e["facts"]) for e in KB)
    print(f"{len(KB)} entries, {nf} facts, {len(CATEGORIES)} categories")
