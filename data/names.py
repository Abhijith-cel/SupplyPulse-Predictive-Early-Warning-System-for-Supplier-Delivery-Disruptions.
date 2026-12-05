"""Realistic, unique, deterministic names for the synthetic suppliers and products.

Uses its own random generator, so the main data generator's random stream (and therefore every
number in the dataset and every trained model) stays exactly as before: only the names change.
"""
import random

_SUFFIXES = ["Industries", "Components", "Logistics", "Trading Co.", "Manufacturing",
             "Exports", "Supply", "Global", "Enterprises", "Systems"]

_STEMS = {
    "Asia": ["Shenzhen Meridian", "Mumbai Precision", "Tokyo Hanover", "Bangalore Dynamics",
             "Seoul Apex", "Singapore Pacific", "Chennai Coastal", "Osaka Kiyo", "Hanoi Lotus",
             "Pune Vertex", "Jakarta Nusantara", "Taipei Orion", "Guangzhou Pearl",
             "Dhaka Delta", "Bangkok Siam", "Ahmedabad Textile", "Manila Bayside"],
    "Africa": ["Lagos Savanna", "Nairobi Kilimanjaro", "Cape Horizon", "Accra Gold Coast",
               "Cairo Nile", "Casablanca Atlas", "Johannesburg Karoo", "Addis Highland",
               "Durban Ocean", "Kigali Rift", "Dar es Salaam Zanzibar", "Tunis Carthage",
               "Kumasi Cocoa", "Lusaka Copperbelt"],
    "Europe": ["Rotterdam Delta", "Hamburg Nordlicht", "Milan Arno", "Lyon Rhone",
               "Gdansk Baltic", "Barcelona Iberia", "Vienna Danube", "Stockholm Fjord",
               "Zurich Alpen", "Manchester Mill", "Lisbon Tagus", "Antwerp Scheldt"],
    "North America": ["Chicago Lakeshore", "Toronto Maple", "Houston Gulfstream", "Detroit Motor",
                      "Seattle Cascade", "Monterrey Sierra", "Atlanta Peachtree",
                      "Vancouver Pacific Rim", "Dallas Lone Star", "Ohio Valley"],
    "Middle East": ["Dubai Falcon", "Riyadh Oasis", "Doha Gulf Pearl", "Abu Dhabi Crescent",
                    "Istanbul Bosphorus", "Kuwait Gulf Star", "Amman Petra", "Manama Dilmun",
                    "Muscat Harbour", "Jeddah Red Sea"],
}

_PRODUCTS = {
    "Electronics": ["Industrial Servo Motor", "Wireless Router AX", "LED Display Panel 24in",
                    "Lithium Battery Pack", "USB-C Docking Station", "Bluetooth Speaker",
                    "Smart Thermostat", "Power Bank 20000mAh", "Noise-Cancelling Headphones",
                    "Webcam 1080p", "Mechanical Keyboard", "Portable SSD 1TB",
                    "Surge Protector Strip", "Outdoor Security Camera", "Cordless Mouse"],
    "Apparel": ["Cotton Crew T-Shirt", "Denim Jacket", "Thermal Winter Gloves", "Running Shorts",
                "Wool Blend Sweater", "Rain Poncho", "Work Safety Vest", "Canvas Sneakers",
                "Fleece Hoodie", "Compression Socks 3-Pack", "Leather Belt",
                "Summer Linen Shirt", "Yoga Leggings", "Baseball Cap", "Waterproof Jacket"],
    "Home & Kitchen": ["Stainless Steel Cookware Set", "Electric Kettle 1.7L",
                       "Non-Stick Frying Pan", "Vacuum Food Containers", "Air Fryer 5L",
                       "Bamboo Cutting Board", "Ceramic Dinner Set", "Memory Foam Pillow",
                       "Cotton Bed Sheet Set", "Hand Blender", "Glass Storage Jars",
                       "Dish Drying Rack", "Rice Cooker 1.8L", "Kitchen Knife Set",
                       "Laundry Basket"],
    "Grocery": ["Basmati Rice 5kg", "Extra Virgin Olive Oil 1L", "Instant Coffee Jar",
                "Whole Wheat Flour 10kg", "Green Tea Box of 100", "Mixed Nuts Pack",
                "Canned Chickpeas Case", "Pasta Penne 500g", "Sunflower Oil 5L",
                "Organic Honey 500g", "Tomato Ketchup Bottles", "Rolled Oats 1kg",
                "Ground Black Pepper 200g", "Peanut Butter Jar", "Mineral Water 24-Pack"],
    "Sports": ["Yoga Mat Pro", "Adjustable Dumbbell Set", "Football Size 5",
               "Cricket Bat Willow", "Badminton Racket Pair", "Resistance Band Kit",
               "Cycling Helmet", "Speed Jump Rope", "Tennis Balls 3-Can",
               "Camping Tent 4-Person", "Hydration Backpack", "Boxing Gloves 12oz",
               "Trekking Poles", "Swim Goggles", "Gym Duffel Bag"],
    "Health": ["Digital Thermometer", "Blood Pressure Monitor", "First Aid Kit Large",
               "Vitamin D3 Tablets", "Hand Sanitizer 500ml", "N95 Mask Box", "Pulse Oximeter",
               "Protein Powder 2kg", "Omega-3 Capsules", "Disposable Gloves Box",
               "Elastic Bandage Roll", "Herbal Cough Syrup", "Digital Weighing Scale",
               "Antiseptic Solution 1L", "Orthopedic Knee Support"],
}


def supplier_names(regions: list[str], seed: int = 42) -> list[str]:
    """One unique supplier name per entry of `regions` (region-flavoured)."""
    rnd = random.Random(seed + 1)
    used, out = set(), []
    for region in regions:
        stems = list(_STEMS.get(region) or sum(_STEMS.values(), []))
        rnd.shuffle(stems)
        name = None
        for stem in stems:
            for suffix in rnd.sample(_SUFFIXES, len(_SUFFIXES)):
                cand = f"{stem} {suffix}"
                if cand not in used:
                    name = cand
                    break
            if name:
                break
        if name is None:  # pools exhausted: still guarantee uniqueness
            name = f"{stems[0]} {_SUFFIXES[0]} {len(used) + 1}"
        used.add(name)
        out.append(name)
    return out


def product_names(categories: list[str], seed: int = 42) -> list[str]:
    """One unique product name per entry of `categories`, taken from that category's pool."""
    rnd = random.Random(seed + 2)
    pools = {c: rnd.sample(p, len(p)) for c, p in _PRODUCTS.items()}
    used, out = set(), []
    for cat in categories:
        pool = pools.get(cat) or sum(_PRODUCTS.values(), [])
        base = pool.pop() if pool else f"{cat} Item"
        name, n = base, 1
        while name in used:  # category pool exhausted: add a version suffix
            n += 1
            name = f"{base} Mk{n}"
        used.add(name)
        out.append(name)
    return out