"""Dataset of 50 Nike-style product descriptions used by both search methods.

The descriptions were written for this learning project. They are inspired by
real Nike product lines, but they are NOT official Nike marketing copy and some
specifications are illustrative.
"""

import pandas as pd

# Each row: (product_id, product_name, category, description)
PRODUCTS = [
    # ---------------- Running Shoes (9) ----------------
    ("NK001", "Nike Pegasus 41", "Running Shoes",
     "A versatile everyday road running shoe with a responsive foam midsole and a breathable "
     "engineered mesh upper. The smooth, springy ride suits daily training runs and mixed-pace "
     "workouts, while a secure midfoot band keeps the fit locked in."),
    ("NK002", "Nike Invincible 3", "Running Shoes",
     "A maximum-cushion road shoe made for marathon training and recovery miles. A thick, soft "
     "foam midsole absorbs impact with every stride and protects tired legs and joints, while "
     "the wide rocker shape guides a smooth heel-to-toe roll."),
    ("NK003", "Nike Vomero 18", "Running Shoes",
     "A plush neutral trainer with a high stack of soft cushioning and a roomy, padded collar. "
     "It delivers a gentle landing and a comfortable ride for easy runs of an hour or more, and "
     "the foam stays soft late in the workout."),
    ("NK004", "Nike Zoom Fly 6", "Running Shoes",
     "A race-day running shoe with a full-length carbon-fiber plate and a lightweight, bouncy "
     "foam midsole that returns energy at speed. Built for tempo sessions and races over "
     "distances from 10K to the half marathon, with a firm, snappy feel underfoot."),
    ("NK005", "Nike Alphafly 3", "Running Shoes",
     "An elite marathon racing shoe with a carbon plate, large forefoot Air Zoom units and a "
     "very light, high-stack foam. Engineered to save energy over 26.2 miles, it has a narrow, "
     "race-focused fit and is not intended for casual wear."),
    ("NK006", "Nike Streakfly 2", "Running Shoes",
     "An ultra-light running shoe for fast 5K and 10K racing. The thin midsole keeps your feet "
     "close to the ground for a quick, direct response and the minimal upper cuts weight. It "
     "offers little cushioning, so it suits short, speedy efforts better than long runs."),
    ("NK007", "Nike Pegasus Trail 5", "Running Shoes",
     "A trail running shoe that takes the Pegasus ride off-road. Multi-directional rubber lugs "
     "bite into wet rock, slick roots and loose gravel, a protective rock plate shields the "
     "forefoot, and a gaiter-style collar keeps debris out."),
    ("NK008", "Nike Wildhorse 8", "Running Shoes",
     "A rugged trail shoe for technical terrain, with a deep-lug outsole that holds firm on "
     "steep, muddy descents. A sturdy toe cap and a stable, wide platform protect your feet and "
     "keep you balanced on rocks and uneven ground."),
    ("NK009", "Nike Free Run 5.0", "Running Shoes",
     "A flexible, lightweight running shoe that lets your feet move naturally. The segmented "
     "sole bends easily and builds foot strength on short runs and warm-ups, but it has minimal "
     "support and is not meant for long distances or heavy mileage."),

    # ---------------- Basketball Shoes (5) ----------------
    ("NK010", "Nike LeBron 21", "Basketball Shoes",
     "A powerful basketball shoe with Zoom Air units and a thick foam midsole that absorb the "
     "impact of hard landings and explosive jumps. The supportive upper and wide base keep "
     "bigger players stable through cuts and contact."),
    ("NK011", "Nike KD 17", "Basketball Shoes",
     "A lightweight basketball shoe built for scorers who rely on quick movement. Low-profile "
     "cushioning delivers a close court feel, and a breathable knit upper reduces weight for "
     "fast starts and stops."),
    ("NK012", "Nike Giannis Freak 6", "Basketball Shoes",
     "A durable basketball shoe with a herringbone rubber outsole that gives strong grip on "
     "indoor hardwood and rough outdoor courts. The wide forefoot and firm midfoot support help "
     "control hard drives to the rim."),
    ("NK013", "Nike Ja 2", "Basketball Shoes",
     "A low, agile basketball shoe made for quick changes of direction. The tacky traction "
     "pattern bites the floor on sharp cuts, and the snug, sock-like upper gives guards a close, "
     "responsive fit."),
    ("NK014", "Nike Sabrina 2", "Basketball Shoes",
     "A responsive basketball shoe for fast guards, with a cushioned forefoot for explosive "
     "moves and a durable rubber outsole that is tough enough for outdoor courts. The lockdown "
     "lacing system keeps the foot secure in tight turns."),

    # ---------------- Training Shoes (5) ----------------
    ("NK015", "Nike Metcon 9", "Training Shoes",
     "A stable training shoe for heavy lifts and high-intensity circuits. A flat, firm heel "
     "plate stays steady under the barbell, and a rope-wrap guard on the sidewall resists wear "
     "during climbs, so the shoe handles the toughest gym sessions."),
    ("NK016", "Nike Free Metcon 6", "Training Shoes",
     "A hybrid training shoe that mixes a flexible forefoot for sprints and jumps with a stable "
     "heel for lifting. The breathable mesh upper keeps air moving through short, intense gym "
     "workouts."),
    ("NK017", "Nike Air Zoom TR 1", "Training Shoes",
     "A versatile gym trainer with Zoom Air cushioning in the forefoot for jumps and "
     "plyometric drills. The lightweight, supportive upper and wide stable heel make it a good "
     "all-day choice for class-style training."),
    ("NK018", "Nike Romaleos 4", "Training Shoes",
     "A dedicated weightlifting shoe with a raised, incompressible heel and a locking midfoot "
     "strap that holds the foot steady during squats, snatches and clean-and-jerks. It is stiff "
     "and heavy by design and not made for running."),
    ("NK019", "Nike Zoom Bella 6", "Training Shoes",
     "A comfortable women's training shoe with cushioned sole units for workout classes and "
     "light cardio. The soft lining and flexible forefoot ease bending during lunges and step "
     "routines, and the wide fit suits everyday gym wear."),

    # ---------------- Sportswear (6) ----------------
    ("NK020", "Nike Pro Dri-FIT Tights", "Sportswear",
     "Snug-fitting training tights made with sweat-wicking Dri-FIT fabric that moves moisture "
     "away from your skin so you stay dry. Mesh panels behind the knees add ventilation, and a "
     "flat waistband sits comfortably during squats and sprints."),
    ("NK021", "Nike Swoosh Medium-Support Sports Bra", "Sportswear",
     "A pullover sports bra with padding and a wide elastic band for medium-support workouts "
     "such as cycling, gym classes and jogging. Dri-FIT fabric draws sweat away, and flat seams "
     "reduce chafing."),
    ("NK022", "Nike Tech Fleece Joggers", "Sportswear",
     "Warm joggers made from smooth tech fleece that keeps you warm without bulk, ideal for "
     "chilly mornings, travel and the cool-down after exercising. Zip pockets and tapered "
     "ankles give a clean look."),
    ("NK023", "Nike Pro Compression Long-Sleeve Top", "Sportswear",
     "A close-fitting top with Dri-FIT technology that wicks sweat and dries quickly, with a "
     "stretchy, supportive feel for intense training. Flat seams reduce friction and thumbholes "
     "keep the sleeves in place."),
    ("NK024", "Nike Yoga Luxe Leggings", "Sportswear",
     "Ultra-soft, stretchy leggings with a smooth fabric that moves with you through yoga flows "
     "and stretching. A high waistband stays in place, and the fabric feels gentle against skin "
     "during slow, controlled workouts."),
    ("NK025", "Nike Club Fleece Hoodie", "Sportswear",
     "A cozy pullover hoodie in a brushed fleece blend with a roomy hood and kangaroo pocket. "
     "It is a casual layer for cool evenings and relaxed daily wear rather than hard training, "
     "with a soft interior that feels warm at home or after the gym."),

    # ---------------- T-Shirts (7) ----------------
    ("NK026", "Nike Dri-FIT Rise 365 Running Top", "T-Shirts",
     "A lightweight running top with Dri-FIT technology that wicks sweat away from the body so "
     "you stay dry and comfortable. Breathable mesh panels across the back improve airflow, and "
     "reflective details help visibility on early runs."),
    ("NK027", "Nike Dri-FIT Legend Training Tee", "T-Shirts",
     "A soft, classic-fit training tee in sweat-wicking fabric that dries fast. Its relaxed "
     "shape and tag-free neck give a comfortable feel for gym sessions, and the fabric stays "
     "light even when you work hard."),
    ("NK028", "Nike Dri-FIT ADV TechKnit Ultra", "T-Shirts",
     "A high-performance running shirt with ultra-light, ventilated knit and laser-cut "
     "perforations that let heat escape. Engineered zones of mesh help manage sweat and body "
     "temperature on hard, hot-weather efforts."),
    ("NK029", "Nike Miler Breathe Tee", "T-Shirts",
     "A relaxed, ultra-light tee with a micro-mesh feel for easy everyday workouts. The fabric "
     "wicks sweat and lets air pass through, so you feel fresh whether you are running errands "
     "or running miles."),
    ("NK030", "Nike Sportswear Premium Essentials Tee", "T-Shirts",
     "A heavyweight 100% cotton tee with a relaxed fit and a dense, structured feel. Perfect "
     "for casual summer outings and cool graphic styling, it is made for everyday wear rather "
     "than exercising."),
    ("NK031", "Nike Sportswear Swoosh Graphic Tee", "T-Shirts",
     "A classic cotton jersey tee with a large Swoosh print on the chest and a ribbed crew neck. "
     "Soft and durable after many washes, it is a simple casual layer that pairs with jeans or "
     "shorts."),
    ("NK032", "Nike Dri-FIT UV Run Division Top", "T-Shirts",
     "A lightweight long-sleeve sun top with built-in UPF protection and quick-drying Dri-FIT "
     "fabric. Great for outdoor training on bright days when you need to cover up from the sun "
     "without overheating."),

    # ---------------- Shorts (6) ----------------
    ("NK033", "Nike Challenger 7\" Running Shorts", "Shorts",
     "Lightweight running shorts with a built-in brief liner, Dri-FIT fabric and side vents "
     "that boost airflow when you pick up the pace. A drawcord waistband and a rear zip pocket "
     "keep the fit secure and hold small items."),
    ("NK034", "Nike Stride 5\" Shorts", "Shorts",
     "Breathable Dri-FIT running shorts with an extra-short 5-inch inseam for freedom of "
     "movement. Mesh lining pulls sweat away and a smooth waistband prevents rubbing on "
     "warm-weather long runs."),
    ("NK035", "Nike Flex Stride 2-in-1 Shorts", "Shorts",
     "A two-layer shorts design with a compression inner short for support and a loose outer "
     "layer for coverage. Stretchy woven fabric moves freely through running, cross-training "
     "and gym circuits."),
    ("NK036", "Nike Totality Training Shorts", "Shorts",
     "Training shorts with a stretchy woven fabric and a Dri-FIT liner that wicks moisture "
     "during lifting and HIIT. A wide waistband and secure pockets keep the fit stable through "
     "jumps and burpees."),
    ("NK037", "Nike Icon Basketball Shorts", "Shorts",
     "Loose-fitting mesh basketball shorts that extend past the knee for a classic hoops look. "
     "Light, breathable fabric and a wide elastic waistband allow free movement on the court."),
    ("NK038", "Nike Swim Volley Shorts", "Shorts",
     "Quick-dry swim shorts with a mesh brief liner and a stretch waist for beach days and pool "
     "sessions. A bold print and a side pocket make them a good summer pick for staying cool in "
     "the water."),

    # ---------------- Jackets (6) ----------------
    ("NK039", "Nike Windrunner", "Jackets",
     "A classic lightweight running jacket with a chevron design and a water-repellent finish "
     "that resists light rain and wind. Mesh lining and a packable hood make it easy to carry on "
     "cool, breezy mornings."),
    ("NK040", "Nike Storm-FIT Run Division Jacket", "Jackets",
     "A fully waterproof running jacket with taped seams that block heavy rain. Reflective "
     "details increase visibility in the dark, and underarm vents let heat escape on wet-weather "
     "runs."),
    ("NK041", "Nike Therma-FIT Repel Puffer", "Jackets",
     "A warm synthetic-fill puffer jacket that keeps you warm in freezing temperatures during "
     "outdoor winter exercising. The water-repellent shell sheds snow, and a high collar blocks "
     "cold wind."),
    ("NK042", "Nike Dri-FIT Full-Zip Training Jacket", "Jackets",
     "A lightweight full-zip jacket with Dri-FIT fabric that wicks sweat during warm-ups. Zip "
     "pockets store keys, and the stretchy fabric moves freely for pre-workout drills and "
     "cool-downs."),
    ("NK043", "Nike Club Coaches Jacket", "Jackets",
     "A casual coaches jacket in a woven fabric with a snap-button front and an elastic hem. It "
     "gives a clean, simple look for everyday wear and light wind protection on commutes."),
    ("NK044", "Nike Trail Repel Jacket", "Jackets",
     "A rugged water-repellent shell for mountain and trail running, with a stowable hood and "
     "sturdy fabric that resists scratches from branches. Ventilation panels help release heat "
     "on steep climbs while the shell stays light."),

    # ---------------- Accessories (6) ----------------
    ("NK045", "Nike Brasilia 9.5 Training Duffel Bag", "Accessories",
     "A roomy 60-liter duffel with a main compartment for shoes and clothes, a separate "
     "ventilated pocket for wet or sweaty gear, and padded straps for carrying. The durable "
     "fabric handles daily gym and travel use."),
    ("NK046", "Nike Dri-FIT Headband", "Accessories",
     "A stretchy, absorbent headband in Dri-FIT fabric that catches sweat before it runs into "
     "your eyes. The soft inner band stays put during runs, is ideal for hot summer workouts, "
     "and is easy to wash."),
    ("NK047", "Nike Everyday Plus Cushioned Crew Socks", "Accessories",
     "Soft, cushioned crew socks with extra padding under the heel and ball of the foot to "
     "support your feet through long days of training or standing. Dri-FIT fabric moves sweat "
     "away, and a snug arch band keeps them in place."),
    ("NK048", "Nike Vapor Training Gloves", "Accessories",
     "Padded training gloves with a textured silicone palm that improves grip on barbells, "
     "pull-up bars and kettlebells. The breathable back panel and wrist strap keep hands "
     "protected and comfortable during heavy sets."),
    ("NK049", "Nike Hypercharge Insulated Water Bottle", "Accessories",
     "A stainless-steel insulated bottle that keeps drinks cool for hours, ideal for hot summer "
     "sessions at the gym or on the trail. The leak-proof lid and wide mouth make it easy to "
     "fill, carry and clean."),
    ("NK050", "Nike Lean Running Arm Band", "Accessories",
     "An adjustable phone armband with a stretchy neoprene strap that holds your phone steady "
     "while you run. A small pocket stores keys, and a reflective strip adds visibility for "
     "outdoor workouts."),
]

COLUMNS = ["product_id", "product_name", "category", "description"]


def load_products() -> pd.DataFrame:
    """Return the 50 products as a Pandas DataFrame."""
    products = pd.DataFrame(PRODUCTS, columns=COLUMNS)

    # Safety checks so a typo in the dataset is caught immediately.
    if len(products) != 50:
        raise ValueError(f"Dataset must contain exactly 50 products, found {len(products)}.")
    if products["product_id"].duplicated().any():
        raise ValueError("Duplicate product IDs found in dataset.")
    if products["description"].duplicated().any():
        raise ValueError("Duplicate product descriptions found in dataset.")

    return products


if __name__ == "__main__":
    df = load_products()
    print(f"Loaded {len(df)} products")
    print(df["category"].value_counts())
