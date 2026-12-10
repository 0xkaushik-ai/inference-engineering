"""Tiny shared dataset used across the course.

DOCS    : list of short documents (id = position in the list)
QUERIES : list of (query, set of relevant doc ids)

Queries are deliberately phrased with *different words* than the documents
(e.g. "kitty" vs "cat"), so you can see where keyword search fails and
semantic search succeeds.
"""

DOCS = [
    # 0-4 pets
    "Cats are independent pets that sleep up to sixteen hours a day.",
    "Dogs need daily walks and enjoy playing fetch in the park.",
    "A kitten should visit the veterinarian for vaccinations in its first months.",
    "Goldfish live longer in a large, filtered aquarium than in a small bowl.",
    "Puppies learn commands faster with short training sessions and treats.",
    # 5-9 cooking
    "To bake bread, mix flour, water, yeast and salt, then let the dough rise.",
    "Pasta should be cooked in plenty of salted boiling water until al dente.",
    "A ripe avocado yields slightly when you press it gently.",
    "Marinating chicken overnight makes the meat more tender and flavorful.",
    "Store fresh herbs in a glass of water in the refrigerator.",
    # 10-14 computing
    "A GPU has thousands of cores that run many calculations in parallel.",
    "Python is a popular programming language for data science and scripting.",
    "Restart your router if your home internet connection keeps dropping.",
    "Use a password manager to create a unique password for every account.",
    "SSDs read and write data much faster than spinning hard drives.",
    # 15-19 health
    "Drinking enough water helps regulate body temperature.",
    "Adults should aim for seven to nine hours of sleep each night.",
    "Regular aerobic exercise strengthens the heart and lungs.",
    "Sunscreen protects skin from ultraviolet radiation and sunburn.",
    "Washing hands with soap reduces the spread of infections.",
    # 20-24 finance
    "An emergency fund should cover three to six months of expenses.",
    "Index funds offer broad diversification with low management fees.",
    "Paying your credit card balance in full avoids interest charges.",
    "Inflation reduces the purchasing power of money over time.",
    "A budget tracks income and spending to help you save.",
    # 25-29 travel
    "Check passport expiry dates before booking international flights.",
    "Packing cubes help keep a suitcase organized on long trips.",
    "Jet lag is easier to handle if you adjust your sleep before travelling.",
    "Travel insurance can cover cancelled flights and medical emergencies abroad.",
    "Trains in Europe connect many major cities within a few hours.",
    # 30-34 science
    "Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar.",
    "The Moon's gravity causes the ocean tides on Earth.",
    "Water boils at a lower temperature at high altitude.",
    "Earthquakes happen when tectonic plates suddenly slip past each other.",
    "Light from the Sun takes about eight minutes to reach Earth.",
    # 35-39 sports
    "A marathon is a long-distance running race of about 42 kilometres.",
    "Stretching after a workout can reduce muscle stiffness.",
    "In football, a team scores by getting the ball into the opposing goal.",
    "Swimming is a low-impact sport that works the whole body.",
    "Tennis players need quick footwork to reach the ball in time.",
]

QUERIES = [
    ("how long does a kitty snooze", {0}),
    ("my young cat needs shots", {2}),
    ("teaching a young dog tricks", {4}),
    ("exercise for my pooch", {1}),
    ("how to make a loaf at home", {5}),
    ("is my avocado ready to eat", {7}),
    ("keep basil and parsley fresh", {9}),
    ("hardware for parallel number crunching", {10}),
    ("wifi keeps disconnecting", {12}),
    ("keeping my logins secure", {13}),
    ("how much rest do grown-ups need", {16}),
    ("protect myself from sunburn at the beach", {18}),
    ("money saved for unexpected costs", {20}),
    ("cheap diversified investing", {21}),
    ("avoid paying interest on my card", {22}),
    ("documents needed before flying abroad", {25}),
    ("why does the sea rise and fall", {31}),
    ("why do plants need sunlight", {30}),
    ("how long is a marathon race", {35}),
    ("full body workout that is easy on the joints", {38}),
]

# Topic label for each document (used for filtering and plots).
TOPICS = (["pets"] * 5 + ["cooking"] * 5 + ["computing"] * 5 + ["health"] * 5
          + ["finance"] * 5 + ["travel"] * 5 + ["science"] * 5 + ["sports"] * 5)

# A longer document for the chunking chapters (8 and 15).
HANDBOOK = """Our company handbook explains everyday policies. New employees receive a
laptop on their first day and must enable disk encryption before connecting to the
network. Passwords must be at least twelve characters long and are rotated yearly.
Holidays are requested through the HR portal at least two weeks in advance. Unused
holiday days can be carried over until the end of March of the following year.
Employees may work remotely up to three days per week with manager approval. The
office is open from 7 am to 8 pm on weekdays and closed on public holidays.
Expense reports must include receipts and be submitted within thirty days. Travel
must be booked through the approved travel agency to be reimbursed. Business class
is only allowed for flights longer than eight hours. Parking at the office is free
for employees, but spaces are limited, so cycling and public transport are encouraged."""
