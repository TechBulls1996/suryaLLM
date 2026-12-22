"""Generate NCERT (Class 1-12) + SSC GK India training dataset."""

import os

QA_PAIRS = []

# ---------------------------------------------------------------------------
# NCERT Class 1-5: Environmental Studies (EVS) basics
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What are the five senses of the human body?", "The five senses are sight, hearing, smell, taste, and touch. We see with our eyes, hear with our ears, smell with our nose, taste with our tongue, and feel with our skin."),
    ("Why do we need food?", "We need food to get energy, to grow, and to stay healthy. Food gives our body the nutrients it needs to work properly. Without food, we would become weak and sick."),
    ("What are the different types of houses?", "Houses are of many types depending on the climate and materials available. Kutcha houses are made of mud, straw, and wood. Pucca houses are made of bricks, cement, and steel. In hilly areas, houses have sloping roofs to let snow and rain slide off. In hot deserts, houses have thick walls to keep the inside cool."),
    ("What is a family?", "A family is a group of people who are related to each other and usually live together. A family can be small with just parents and children, called a nuclear family, or large with grandparents, uncles, aunts, and cousins, called a joint family."),
    ("Why do we need water?", "We need water for drinking, cooking, cleaning, bathing, and watering plants. Our body is made up of about 60 percent water. Water helps in digestion, keeps our body temperature normal, and carries nutrients to all parts of the body."),
    ("What are the parts of a plant?", "A plant has six main parts: roots, stem, leaves, flowers, fruits, and seeds. Roots absorb water and nutrients from the soil. The stem carries water and nutrients to other parts. Leaves make food through photosynthesis. Flowers help in reproduction. Fruits protect the seeds. Seeds grow into new plants."),
    ("What are herbivores, carnivores, and omnivores?", "Herbivores are animals that eat only plants, like cows, deer, and rabbits. Carnivores are animals that eat only other animals, like lions, tigers, and eagles. Omnivores are animals that eat both plants and animals, like bears, crows, and humans."),
    ("What is the water cycle?", "The water cycle is the continuous movement of water on Earth. The Sun heats water in rivers, lakes, and oceans, turning it into water vapor through evaporation. The vapor rises, cools, and forms clouds through condensation. When clouds become heavy, water falls back as rain or snow, called precipitation. This water flows into rivers and oceans, and the cycle repeats."),
    ("Why do we need air?", "We need air to breathe. Air contains oxygen, which is essential for all living things. Plants also need carbon dioxide from the air to make food. Air helps in burning, flying kites, drying clothes, and turning windmills."),
    ("What are the different seasons in India?", "India has mainly three seasons. Summer is from March to June when it is very hot. The rainy season or monsoon is from July to September when it rains heavily. Winter is from November to February when it is cold. Some regions also experience spring and autumn."),
]

# ---------------------------------------------------------------------------
# NCERT Class 6-8: Science
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the difference between a mixture and a compound?", "A mixture is formed by physically mixing two or more substances, and they can be separated by physical methods like filtering or evaporation. A compound is formed by a chemical reaction between two or more elements in a fixed ratio, and it can only be separated by chemical methods. For example, salt water is a mixture, while water (H2O) is a compound."),
    ("What is an ecosystem?", "An ecosystem is a community of living organisms interacting with each other and their non-living environment. It includes plants, animals, microorganisms, soil, water, air, and sunlight. Examples include forests, deserts, oceans, and ponds. Each organism plays a role in maintaining the balance of the ecosystem."),
    ("What is the difference between acids and bases?", "Acids are substances that taste sour, turn blue litmus paper red, and have a pH less than 7. Examples include lemon juice and vinegar. Bases are substances that taste bitter, feel slippery, turn red litmus paper blue, and have a pH greater than 7. Examples include soap and baking soda. When an acid and a base react, they form salt and water in a process called neutralization."),
    ("How does the human digestive system work?", "The digestive system breaks down food into nutrients the body can use. Food enters through the mouth where teeth chew it and saliva begins digestion. It passes through the food pipe to the stomach, where acids break it down further. In the small intestine, nutrients are absorbed into the blood. The large intestine absorbs water, and waste is expelled through the anus."),
    ("What is respiration?", "Respiration is the process by which living organisms take in oxygen and release carbon dioxide to produce energy. In humans, we breathe in air through the nose. The air travels to the lungs where oxygen passes into the blood. The blood carries oxygen to cells where it is used to break down glucose and release energy. Carbon dioxide is produced as waste and exhaled out."),
    ("What are the three types of rocks?", "The three types of rocks are igneous, sedimentary, and metamorphic. Igneous rocks form when hot molten magma cools and solidifies, like granite and basalt. Sedimentary rocks form when layers of sediment are compressed over time, like sandstone and limestone. Metamorphic rocks form when existing rocks are changed by heat and pressure, like marble from limestone and slate from shale."),
    ("What is photosynthesis?", "Photosynthesis is the process by which green plants make their own food using sunlight, water, and carbon dioxide. It takes place mainly in the leaves where chlorophyll, a green pigment, captures sunlight. The plant absorbs carbon dioxide from the air and water from the soil. Using sunlight energy, it converts these into glucose and oxygen. The oxygen is released into the air."),
    ("What is friction?", "Friction is a force that opposes the motion of one surface over another. It is caused by the roughness of surfaces in contact. Friction can be useful, like when we walk or write, and it can be a problem, like when it causes wear and tear in machines. Friction can be reduced by using lubricants, ball bearings, or making surfaces smoother."),
    ("What are metals and non-metals?", "Metals are elements that are usually shiny, hard, and good conductors of heat and electricity. Examples include iron, copper, gold, and aluminium. They are malleable and ductile. Non-metals are usually dull, brittle, and poor conductors. Examples include carbon, sulphur, oxygen, and nitrogen. Non-metals are essential for life, as oxygen and carbon are found in all living things."),
    ("What is the structure of an atom?", "An atom is the smallest unit of matter. It has three main parts: protons, neutrons, and electrons. Protons have a positive charge and neutrons have no charge; together they form the nucleus at the center. Electrons have a negative charge and orbit the nucleus in shells. The number of protons determines the element. For example, hydrogen has 1 proton and carbon has 6."),
]

# ---------------------------------------------------------------------------
# NCERT Class 9-10: Science
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is Newton's second law of motion?", "Newton's second law states that the force acting on an object is equal to its mass multiplied by its acceleration, written as F = ma. This means that a heavier object needs more force to accelerate at the same rate as a lighter object. It also means that the same force will produce less acceleration on a heavier object."),
    ("What is Ohm's law?", "Ohm's law states that the current flowing through a conductor is directly proportional to the voltage across it, provided the temperature remains constant. It is written as V = IR, where V is voltage, I is current, and R is resistance. This law helps us understand how electricity flows in circuits."),
    ("What is the periodic table?", "The periodic table is a chart that organizes all known chemical elements by their atomic number. Elements in the same column, called a group, have similar chemical properties. Elements in the same row, called a period, have the same number of electron shells. The table was first proposed by Dmitri Mendeleev in 1869."),
    ("What is heredity?", "Heredity is the passing of traits from parents to offspring through genes. Genes are segments of DNA that carry instructions for making proteins. Each person inherits one set of genes from each parent. Some traits like eye color and blood type are determined by genes. Gregor Mendel, the father of genetics, first studied heredity using pea plants."),
    ("What is the law of conservation of energy?", "The law of conservation of energy states that energy can neither be created nor destroyed. It can only be converted from one form to another. The total energy of a closed system remains constant. For example, when a ball falls, its potential energy converts to kinetic energy, but the total energy stays the same."),
    ("What is chemical bonding?", "Chemical bonding is the process by which atoms combine to form molecules or compounds. There are three main types: ionic bonding, where one atom gives electrons to another; covalent bonding, where atoms share electrons; and metallic bonding, where electrons are shared among many metal atoms. The type of bond depends on the properties of the atoms involved."),
    ("What is the theory of evolution by natural selection?", "Charles Darwin proposed that all species evolve over time through natural selection. Organisms that are better adapted to their environment are more likely to survive and reproduce. These favorable traits are passed to the next generation. Over many generations, this leads to changes in species. This theory explains the diversity of life on Earth."),
    ("What is electromagnetic induction?", "Electromagnetic induction is the production of an electric current by changing the magnetic field around a conductor. It was discovered by Michael Faraday. When a magnet is moved near a coil of wire, or when a coil is moved near a magnet, an electric current is produced. This principle is used in generators, transformers, and many electrical devices."),
    ("What are carbon compounds?", "Carbon compounds are molecules that contain carbon atoms bonded with other elements like hydrogen, oxygen, and nitrogen. Carbon can form four bonds and can create long chains and rings, making millions of different compounds possible. Organic chemistry is the study of carbon compounds. Examples include methane, ethanol, acetic acid, and glucose."),
    ("What is the human excretory system?", "The excretory system removes waste products from the body. The kidneys are the main organs, filtering blood to remove urea, excess water, and salts, producing urine. Each kidney contains millions of tiny filters called nephrons. Urine passes through the ureters to the bladder, where it is stored and then expelled. The lungs also excrete carbon dioxide, and the skin excretes sweat."),
]

# ---------------------------------------------------------------------------
# NCERT Class 11-12: Physics
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the difference between speed and velocity?", "Speed is a scalar quantity that tells how fast an object is moving, measured as distance divided by time. Velocity is a vector quantity that tells both how fast and in which direction an object is moving. For example, a car moving at 60 km/h has speed, but a car moving at 60 km/h towards north has velocity. Speed is always positive, but velocity can be negative."),
    ("What is thermodynamics?", "Thermodynamics is the branch of physics that deals with heat, work, and energy. It has four laws. The zeroth law defines temperature. The first law states that energy is conserved. The second law states that entropy of an isolated system always increases. The third law states that absolute zero temperature cannot be reached."),
    ("What is the photoelectric effect?", "The photoelectric effect is the emission of electrons from a metal surface when light of sufficient frequency falls on it. Albert Einstein explained it using the concept of photons. Each photon carries energy equal to its frequency times Planck's constant. If this energy exceeds the work function of the metal, an electron is ejected. This proved that light has particle nature."),
    ("What is wave-particle duality?", "Wave-particle duality is the concept that every particle or quantum entity exhibits both wave and particle properties. Light behaves as a wave in phenomena like interference and diffraction, but as a particle in the photoelectric effect. Similarly, electrons can show wave-like behavior. This duality is a fundamental principle of quantum mechanics."),
    ("What is the law of gravitation?", "Newton's law of universal gravitation states that every object in the universe attracts every other object with a force proportional to the product of their masses and inversely proportional to the square of the distance between them. The formula is F = G times m1 times m2 divided by r squared, where G is the gravitational constant."),
]

# ---------------------------------------------------------------------------
# NCERT Class 11-12: Chemistry
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the mole concept?", "A mole is a unit that measures the amount of a substance. One mole contains 6.022 times 10 to the power 23 particles, known as Avogadro's number. This can be atoms, molecules, or ions. The molar mass of a substance is the mass of one mole of that substance in grams. For example, one mole of carbon weighs 12 grams."),
    ("What are the states of matter?", "Matter exists in three main states: solid, liquid, and gas. In solids, particles are closely packed and have a fixed shape and volume. In liquids, particles are less tightly packed and have a fixed volume but take the shape of the container. In gases, particles are far apart and have neither fixed shape nor fixed volume. Plasma and Bose-Einstein condensate are other states."),
    ("What is electrochemistry?", "Electrochemistry is the branch of chemistry that studies the relationship between electrical energy and chemical reactions. It includes the study of galvanic cells, which convert chemical energy to electrical energy, and electrolytic cells, which use electrical energy to drive chemical reactions. Batteries, fuel cells, and electroplating are practical applications."),
    ("What is chemical equilibrium?", "Chemical equilibrium is a state where the rate of the forward reaction equals the rate of the reverse reaction. At equilibrium, the concentrations of reactants and products remain constant but are not necessarily equal. Le Chatelier's principle states that if a system at equilibrium is disturbed, it will shift to counteract the change."),
    ("What are hydrocarbons?", "Hydrocarbons are organic compounds made up of only carbon and hydrogen atoms. They are classified as alkanes with single bonds, alkenes with double bonds, and alkynes with triple bonds. Methane, ethylene, and acetylene are examples. Hydrocarbons are the main components of fossil fuels like petroleum and natural gas."),
]

# ---------------------------------------------------------------------------
# NCERT Class 11-12: Biology
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is cell division?", "Cell division is the process by which a cell divides into two or more daughter cells. There are two main types: mitosis and meiosis. Mitosis produces two identical cells and is used for growth and repair. Meiosis produces four cells with half the number of chromosomes and is used to make reproductive cells like sperm and eggs."),
    ("What is the structure of DNA?", "DNA has a double helix structure, like a twisted ladder. The two strands are made of sugar and phosphate molecules. The rungs of the ladder are made of pairs of nitrogen bases: adenine pairs with thymine, and guanine pairs with cytosine. This structure was discovered by James Watson and Francis Crick in 1953. DNA carries the genetic instructions for all living organisms."),
    ("What is ecology?", "Ecology is the study of how living organisms interact with each other and their environment. It includes the study of ecosystems, food chains, food webs, and energy flow. Ecologists study populations, communities, and biomes. Understanding ecology helps us protect biodiversity and manage natural resources sustainably."),
    ("What is the human nervous system?", "The human nervous system controls and coordinates all body functions. It has two main parts: the central nervous system, which includes the brain and spinal cord, and the peripheral nervous system, which includes nerves that connect the CNS to the rest of the body. Neurons are the basic units that transmit electrical signals. The brain processes information and controls voluntary and involuntary actions."),
    ("What is biotechnology?", "Biotechnology is the use of living organisms or their products for practical purposes. It includes genetic engineering, where genes are modified to create desired traits. Applications include producing medicines like insulin, developing genetically modified crops for better yield, DNA fingerprinting for forensic science, and gene therapy for treating genetic diseases."),
]

# ---------------------------------------------------------------------------
# NCERT: Mathematics concepts
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What are natural numbers?", "Natural numbers are the counting numbers starting from 1, 2, 3, 4, 5 and so on. They do not include zero, negative numbers, fractions, or decimals. When we include zero with natural numbers, we get whole numbers. Natural numbers are used for counting objects in everyday life."),
    ("What is the Pythagoras theorem?", "The Pythagoras theorem states that in a right-angled triangle, the square of the hypotenuse is equal to the sum of the squares of the other two sides. If the sides are a, b, and the hypotenuse is c, then a squared plus b squared equals c squared. For example, in a triangle with sides 3, 4, and 5: 9 plus 16 equals 25."),
    ("What are prime numbers?", "Prime numbers are numbers greater than 1 that have exactly two factors: 1 and themselves. For example, 2, 3, 5, 7, 11, 13, 17, 19, and 23 are prime numbers. The number 2 is the only even prime number. Numbers that have more than two factors are called composite numbers."),
    ("What is the quadratic formula?", "The quadratic formula is used to find the values of x in a quadratic equation of the form ax squared plus bx plus c equals zero. The formula is x equals negative b plus or minus the square root of b squared minus 4ac, all divided by 2a. The expression b squared minus 4ac is called the discriminant and tells us how many real solutions exist."),
    ("What is trigonometry?", "Trigonometry is the branch of mathematics that studies the relationships between the sides and angles of triangles. The three main ratios are sine, cosine, and tangent. For a right triangle, sine equals opposite over hypotenuse, cosine equals adjacent over hypotenuse, and tangent equals opposite over adjacent. It is widely used in physics, engineering, and navigation."),
    ("What is probability?", "Probability is the branch of mathematics that measures how likely an event is to occur. It is calculated as the number of favorable outcomes divided by the total number of possible outcomes. Probability ranges from 0, meaning impossible, to 1, meaning certain. For example, the probability of getting heads when flipping a fair coin is 0.5 or 50 percent."),
    ("What is calculus?", "Calculus is an advanced branch of mathematics with two main branches. Differential calculus deals with rates of change and slopes of curves using derivatives. Integral calculus deals with finding areas under curves and accumulation using integrals. It was independently developed by Isaac Newton and Gottfried Leibniz. Calculus is essential in physics, engineering, and economics."),
    ("What is statistics?", "Statistics is the branch of mathematics that deals with collecting, organizing, analyzing, and interpreting data. It includes finding measures like mean, median, and mode to describe data. Statistics helps in making decisions based on data. It is used in fields like economics, medicine, sports, and social sciences."),
]

# ---------------------------------------------------------------------------
# NCERT: Social Science - History
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What was the Indus Valley Civilization?", "The Indus Valley Civilization was one of the oldest urban civilizations in the world, flourishing around 2500 BC in the Indian subcontinent. Major cities included Harappa and Mohenjo-daro in present-day Pakistan. The civilization had advanced urban planning with grid-pattern streets, drainage systems, and public baths. People engaged in agriculture, trade, and crafts."),
    ("Who was Ashoka the Great?", "Ashoka was an emperor of the Maurya dynasty who ruled most of the Indian subcontinent from 268 to 232 BC. After the brutal Kalinga war, he was deeply moved by the suffering and embraced Buddhism. He promoted non-violence, religious tolerance, and welfare of his people. He spread Buddhism across Asia and his edicts on pillars and rocks can still be found across India."),
    ("What was the Mughal Empire?", "The Mughal Empire ruled most of the Indian subcontinent from the early 16th to the mid-19th century. Founded by Babur in 1526 after the Battle of Panipat, the empire reached its peak under Akbar, Jahangir, Shah Jahan, and Aurangzeb. The Mughals built magnificent structures like the Taj Mahal, Red Fort, and Fatehpur Sikri. They contributed greatly to art, architecture, and culture."),
    ("What was the Indian independence movement?", "The Indian independence movement was a long struggle against British colonial rule that lasted from the mid-1800s to 1947. Key leaders included Mahatma Gandhi, Jawaharlal Nehru, Subhas Chandra Bose, Bhagat Singh, and Sardar Patel. Important events include the Revolt of 1857, the Non-Cooperation Movement, the Salt March, and the Quit India Movement. India gained independence on August 15, 1947."),
    ("Who was Mahatma Gandhi?", "Mahatma Gandhi, born on October 2, 1869, was the leader of the Indian independence movement against British rule. He promoted non-violence and civil disobedience as tools for political change. He led major movements like Non-Cooperation, Salt March, and Quit India. He is called the Father of the Nation in India. He was assassinated on January 30, 1948."),
    ("What was the Revolt of 1857?", "The Revolt of 1857, also called the First War of Indian Independence, was a major uprising against the British East India Company. It began when Indian soldiers, called sepoys, rebelled at Meerut on May 10, 1857. The revolt spread to Delhi, Lucknow, Kanpur, and Jhansi. Key leaders included Mangal Pandey, Rani Lakshmibai, and Tantia Tope. Though it failed, it led to the end of company rule and direct British Crown control."),
    ("What was the Gupta Empire?", "The Gupta Empire ruled much of the Indian subcontinent from the 4th to 6th century AD and is known as the Golden Age of India. Under rulers like Chandragupta I, Samudragupta, and Chandragupta II, there were great advances in science, mathematics, astronomy, art, and literature. Aryabhata calculated the value of pi, and Kalidasa wrote famous literary works during this period."),
    ("What was the Chola dynasty?", "The Chola dynasty was one of the longest-ruling dynasties in South Indian history, lasting from the 3rd century BC to the 13th century AD. Under Rajaraja Chola I and Rajendra Chola I, the empire extended across South India, Sri Lanka, and parts of Southeast Asia. They built magnificent temples like the Brihadeeswarar Temple in Thanjavur and had a powerful navy."),
]

# ---------------------------------------------------------------------------
# NCERT: Social Science - Geography
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What are the physical features of India?", "India has diverse physical features. The Himalayas in the north are young fold mountains. The Indo-Gangetic Plain is a fertile alluvial plain. The Thar Desert lies in the west. The Peninsular Plateau is an ancient landmass with the Deccan Plateau. The coastal plains run along the eastern and western coasts. India also has islands: the Andaman and Nicobar in the Bay of Bengal and Lakshadweep in the Arabian Sea."),
    ("What are the major rivers of India?", "India has many major rivers. The Ganga is the longest river flowing entirely within India, originating from the Gangotri glacier. The Yamuna, Godavari, Krishna, Narmada, Kaveri, Brahmaputra, and Mahanadi are other important rivers. Rivers in India are classified as Himalayan rivers, which are perennial, and Peninsular rivers, which are mostly seasonal and rain-fed."),
    ("What is the climate of India?", "India has a monsoon type of climate. It has four seasons: winter from December to February, summer from March to May, the monsoon or rainy season from June to September, and the retreating monsoon from October to November. The climate varies from tropical in the south to temperate in the north. The monsoon brings most of India's annual rainfall."),
    ("What are the major soil types in India?", "India has six major types of soil. Alluvial soil is found in river plains and is very fertile. Black soil or regur is found in the Deccan Plateau and is good for growing cotton. Red soil is found in areas of low rainfall. Laterite soil is found in heavy rainfall areas. Desert soil is found in Rajasthan. Mountain soil is found in hilly regions."),
    ("What are the natural vegetation zones of India?", "India has five main types of natural vegetation. Tropical evergreen forests are found in areas with heavy rainfall like the Western Ghats. Tropical deciduous forests are the most widespread and shed leaves in dry season. Thorn forests are found in dry areas. Montane forests are found in mountainous regions. Mangrove forests are found in coastal areas like the Sundarbans."),
]

# ---------------------------------------------------------------------------
# NCERT: Social Science - Civics and Indian Polity
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the Constitution of India?", "The Constitution of India is the supreme law of the country. It was adopted on November 26, 1949 and came into effect on January 26, 1950, which is celebrated as Republic Day. Dr. B.R. Ambedkar was the chairman of the drafting committee. The Constitution establishes India as a sovereign, socialist, secular, democratic republic and guarantees fundamental rights to all citizens."),
    ("What are the Fundamental Rights in India?", "The Indian Constitution guarantees six Fundamental Rights to all citizens. They are: Right to Equality, Right to Freedom, Right against Exploitation, Right to Freedom of Religion, Cultural and Educational Rights, and Right to Constitutional Remedies. These rights protect citizens from discrimination and ensure basic freedoms. They can be enforced by the Supreme Court."),
    ("What is the Preamble of the Indian Constitution?", "The Preamble is the introduction to the Indian Constitution. It declares India to be a sovereign, socialist, secular, democratic republic. It aims to secure justice, liberty, equality, and fraternity for all citizens. The words socialist, secular, and integrity were added by the 42nd Amendment in 1976. The Preamble reflects the ideals and philosophy of the Constitution."),
    ("What is the Parliament of India?", "The Parliament of India is the supreme legislative body of the country. It consists of two houses: the Rajya Sabha or Council of States, which is the upper house, and the Lok Sabha or House of the People, which is the lower house. The President of India is also a part of Parliament. Parliament makes laws, controls the budget, and holds the government accountable."),
    ("What is the difference between Lok Sabha and Rajya Sabha?", "Lok Sabha is the lower house with 545 members directly elected by the people for a term of 5 years. Rajya Sabha is the upper house with 245 members, mostly elected by state legislatures for a term of 6 years, with one-third retiring every two years. Lok Sabha has more power over money bills. The Prime Minister must have the support of the majority in Lok Sabha."),
    ("What are the Directive Principles of State Policy?", "The Directive Principles of State Policy are guidelines for the government to follow while making laws and policies. They are listed in Part IV of the Constitution. They aim to establish social and economic justice, ensure a decent standard of living, and promote the welfare of the people. Unlike Fundamental Rights, they are not enforceable by courts but are fundamental in governance."),
    ("What is the role of the President of India?", "The President of India is the head of state and the supreme commander of the armed forces. The President is elected by an electoral college consisting of elected members of Parliament and state legislatures for a term of 5 years. The President appoints the Prime Minister, gives assent to bills passed by Parliament, and can declare national emergencies. The role is largely ceremonial as real executive power lies with the Prime Minister and the Council of Ministers."),
    ("What is Panchayati Raj?", "Panchayati Raj is the system of local self-government in rural India. It was strengthened by the 73rd Constitutional Amendment in 1992. It has three tiers: Gram Panchayat at the village level, Panchayat Samiti at the block level, and Zila Parishad at the district level. It aims to bring democracy to the grassroots level and involve people in local governance."),
]

# ---------------------------------------------------------------------------
# SSC GK: Indian States and Capitals
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("How many states are there in India?", "India has 28 states and 8 Union Territories as of 2024. Each state has its own elected government, while Union Territories are mostly governed directly by the central government. The newest states are Telangana, formed in 2014, and the newest Union Territories are Jammu and Kashmir and Ladakh, formed in 2019."),
    ("What is the capital of Maharashtra?", "The capital of Maharashtra is Mumbai. Mumbai is also the financial capital of India and the most populous city in the country. It is home to the Bombay Stock Exchange, the Reserve Bank of India, and the Hindi film industry known as Bollywood."),
    ("What is the capital of Uttar Pradesh?", "The capital of Uttar Pradesh is Lucknow. Uttar Pradesh is the most populous state in India. Lucknow is known for its Nawabi culture, Mughal architecture, and famous landmarks like the Bara Imambara and Rumi Darwaza."),
    ("What is the capital of Tamil Nadu?", "The capital of Tamil Nadu is Chennai, formerly known as Madras. Chennai is a major cultural, economic, and educational center in South India. It is known for its classical music, temples, and the Marina Beach, one of the longest urban beaches in the world."),
    ("What is the capital of Karnataka?", "The capital of Karnataka is Bengaluru, also known as Bangalore. Bengaluru is known as the Silicon Valley of India because it is a major hub for the information technology industry. It has a pleasant climate and is home to many tech companies and startups."),
    ("What is the capital of West Bengal?", "The capital of West Bengal is Kolkata, formerly known as Calcutta. Kolkata was the capital of British India until 1911. It is known for its rich cultural heritage, literary tradition, the Howrah Bridge, Victoria Memorial, and being the home of Nobel laureate Rabindranath Tagore."),
    ("What is the capital of Rajasthan?", "The capital of Rajasthan is Jaipur, also known as the Pink City because of the color of its buildings. Rajasthan is the largest state in India by area. Jaipur is known for the Hawa Mahal, Amer Fort, and City Palace."),
    ("What is the capital of Gujarat?", "The capital of Gujarat is Gandhinagar, named after Mahatma Gandhi. Gujarat is known for its industrial growth, the Gir National Park which is home to Asiatic lions, and the Statue of Unity, the tallest statue in the world at 182 meters."),
    ("What is the capital of Kerala?", "The capital of Kerala is Thiruvananthapuram, also known as Trivandrum. Kerala is known as God's Own Country for its natural beauty, backwaters, and beaches. It has the highest literacy rate in India."),
    ("What is the capital of Madhya Pradesh?", "The capital of Madhya Pradesh is Bhopal. Madhya Pradesh is called the Heart of India because of its central location. It is known for Khajuraho temples, Sanchi Stupa, and several national parks including Kanha and Bandhavgarh."),
]

# ---------------------------------------------------------------------------
# SSC GK: National Symbols of India
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the national animal of India?", "The national animal of India is the Bengal Tiger. It was adopted as the national animal in 1973 to highlight the importance of wildlife conservation. Project Tiger was launched the same year to protect tigers from extinction. India has the largest population of tigers in the world."),
    ("What is the national bird of India?", "The national bird of India is the Indian Peacock, also known as the peafowl. It was declared the national bird in 1963. The peacock is known for its beautiful and colorful feathers, which it displays in a fan shape during its courtship dance."),
    ("What is the national flower of India?", "The national flower of India is the Lotus. It is a sacred flower in Indian culture and symbolizes purity, beauty, and divinity. The lotus grows in muddy water but blooms beautifully above the surface, symbolizing rising above difficulties."),
    ("What is the national emblem of India?", "The national emblem of India is an adaptation of the Lion Capital of Ashoka at Sarnath. It features four Asiatic lions standing back to back on a circular base. The base has a horse, a bull, an elephant, and a lion separated by wheels. The words Satyameva Jayate, meaning Truth Alone Triumphs, are inscribed below."),
    ("What is the national anthem of India?", "The national anthem of India is Jana Gana Mana, written by Rabindranath Tagore. It was first sung at the Calcutta session of the Indian National Congress on December 27, 1911. It was adopted as the national anthem on January 24, 1950. It takes about 52 seconds to sing the full version."),
    ("What is the national song of India?", "The national song of India is Vande Mataram, written by Bankim Chandra Chattopadhyay. It first appeared in his novel Anandamath in 1882. The song played an important role in the Indian independence movement and inspired freedom fighters. It was adopted as the national song on January 24, 1950."),
    ("What is the national flag of India?", "The national flag of India is called the Tiranga or Tricolor. It has three horizontal stripes: saffron at the top representing courage, white in the middle representing peace and truth, and green at the bottom representing faith and fertility. In the center of the white stripe is a navy blue Ashoka Chakra with 24 spokes, representing the wheel of law."),
    ("What is the national currency of India?", "The national currency of India is the Indian Rupee, symbolized by the sign which was adopted in 2010. One rupee is divided into 100 paise. The Reserve Bank of India is responsible for issuing currency notes. The Indian rupee is used as the official currency across all states and union territories of India."),
    ("What is the national game of India?", "India does not have an officially declared national game. Hockey is popularly believed to be the national game, as the Indian hockey team won six consecutive Olympic gold medals from 1928 to 1956. However, the government has stated that no sport has been officially designated as the national game."),
    ("What is the national tree of India?", "The national tree of India is the Banyan Tree, known as Bargad in Hindi. It is known for its enormous size and long life. The banyan tree has aerial roots that grow down from its branches into the soil, forming additional trunks. It symbolizes immortality and is considered sacred in Indian culture."),
]

# ---------------------------------------------------------------------------
# SSC GK: Important Dates and Events in India
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("When is Republic Day celebrated in India?", "Republic Day is celebrated on January 26 every year. On this day in 1950, the Constitution of India came into effect, replacing the Government of India Act of 1935. A grand parade is held at Rajpath in New Delhi, showcasing India's military strength, cultural diversity, and achievements."),
    ("When is Independence Day celebrated in India?", "Independence Day is celebrated on August 15 every year. On this day in 1947, India gained independence from British rule after nearly 200 years. The Prime Minister hoists the national flag at the Red Fort in Delhi and addresses the nation."),
    ("When is Gandhi Jayanti celebrated?", "Gandhi Jayanti is celebrated on October 2, the birthday of Mahatma Gandhi. It is one of the three national holidays in India, along with Republic Day and Independence Day. The day is also observed internationally as the International Day of Non-Violence by the United Nations."),
    ("What is Teachers Day in India?", "Teachers Day in India is celebrated on September 5, the birthday of Dr. Sarvepalli Radhakrishnan, who was the second President of India and a distinguished teacher and philosopher. Students honor their teachers on this day for their contributions to education and society."),
    ("What is Children Day in India?", "Children's Day in India is celebrated on November 14, the birthday of Jawaharlal Nehru, the first Prime Minister of India. Nehru was fondly known as Chacha Nehru for his love for children. Schools organize special events, games, and activities for children on this day."),
]

# ---------------------------------------------------------------------------
# SSC GK: Indian Economy
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the Reserve Bank of India?", "The Reserve Bank of India, or RBI, is the central bank of India established on April 1, 1935. It manages the country's monetary policy, issues currency notes, regulates the banking system, and maintains financial stability. The RBI is headquartered in Mumbai and is headed by the Governor."),
    ("What are the Five Year Plans of India?", "Five Year Plans were economic development programs launched by the Planning Commission of India starting in 1951. The first plan focused on agriculture, the second on industrialization. India had twelve Five Year Plans from 1951 to 2017. In 2015, the Planning Commission was replaced by NITI Aayog, which follows a different approach to economic planning."),
    ("What is GST?", "GST stands for Goods and Services Tax. It is a comprehensive indirect tax levied on the supply of goods and services across India. GST was implemented on July 1, 2017, replacing multiple indirect taxes like excise duty, service tax, and VAT. It aims to create a unified national market with the slogan One Nation, One Tax."),
    ("What is the Green Revolution?", "The Green Revolution refers to the period in the 1960s and 1970s when India adopted new agricultural technologies to increase food production. It was led by M.S. Swaminathan, known as the Father of the Green Revolution in India. High-yielding varieties of wheat and rice, chemical fertilizers, and irrigation helped India become self-sufficient in food grains."),
    ("What are the major industries in India?", "India has diverse industries including information technology, pharmaceuticals, textiles, automobiles, steel, chemicals, and agriculture. The IT industry, centered in Bengaluru, Hyderabad, and Pune, is a major contributor to the economy. India is the largest producer of milk and the second largest producer of rice and wheat in the world."),
]

# ---------------------------------------------------------------------------
# SSC GK: Famous Personalities of India
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("Who was Jawaharlal Nehru?", "Jawaharlal Nehru was the first Prime Minister of India, serving from 1947 to 1964. He was a key leader of the Indian independence movement and a close associate of Mahatma Gandhi. He promoted modern scientific and industrial development, established IITs and IIMs, and initiated the Non-Aligned Movement in international relations. He is called the architect of modern India."),
    ("Who was Dr. B.R. Ambedkar?", "Dr. Bhimrao Ramji Ambedkar was the chairman of the drafting committee of the Indian Constitution and is known as the Father of the Indian Constitution. Born on April 14, 1891, he fought against caste discrimination and social inequality. He was a scholar, lawyer, and politician who worked for the rights of Dalits and marginalized communities. He converted to Buddhism in 1956."),
    ("Who was Subhas Chandra Bose?", "Subhas Chandra Bose, also known as Netaji, was a prominent leader of the Indian independence movement. He founded the Indian National Army to fight the British with armed resistance. His famous slogan was Give me blood and I will give you freedom. He sought help from Japan and Germany during World War II to free India from British rule."),
    ("Who was Rabindranath Tagore?", "Rabindranath Tagore was a Bengali poet, writer, and philosopher who became the first Indian to win the Nobel Prize in Literature in 1913 for his work Gitanjali. He wrote the national anthems of both India, Jana Gana Mana, and Bangladesh, Amar Sonar Bangla. He founded Visva-Bharati University at Shantiniketan and was given the title of Gurudev."),
    ("Who was APJ Abdul Kalam?", "Dr. APJ Abdul Kalam was the 11th President of India, serving from 2002 to 2007. He was known as the Missile Man of India for his work on the development of ballistic missile and space rocket technology. Before becoming President, he was a scientist at ISRO and DRDO. He was a beloved figure who inspired millions of young Indians to pursue science and education."),
    ("Who was Sardar Vallabhbhai Patel?", "Sardar Vallabhbhai Patel was the first Deputy Prime Minister and Home Minister of India. He is known as the Iron Man of India for his role in uniting over 560 princely states into the Indian Union after independence. The Statue of Unity in Gujarat, the tallest statue in the world, was built in his honor."),
    ("Who is Sachin Tendulkar?", "Sachin Tendulkar is considered one of the greatest cricketers of all time. Known as the Master Blaster and the God of Cricket, he played international cricket for India from 1989 to 2013. He holds numerous records including being the highest run-scorer in both Test and One Day International cricket. He was awarded the Bharat Ratna, India's highest civilian award, in 2014."),
]

# ---------------------------------------------------------------------------
# SSC GK: Science and Technology in India
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is ISRO?", "ISRO stands for the Indian Space Research Organisation. It was founded on August 15, 1969, and is headquartered in Bengaluru. ISRO has achieved many milestones including the Chandrayaan missions to the Moon, the Mars Orbiter Mission called Mangalyaan, and launching satellites at low cost. India became the first country to reach Mars orbit on its first attempt in 2014."),
    ("What is the Chandrayaan mission?", "Chandrayaan is India's Moon exploration program by ISRO. Chandrayaan-1, launched in 2008, discovered water molecules on the Moon's surface. Chandrayaan-2, launched in 2019, included an orbiter, lander, and rover. Chandrayaan-3, launched in 2023, successfully landed near the Moon's south pole, making India the first country to achieve a soft landing in that region."),
    ("What was the Mangalyaan mission?", "Mangalyaan, also called the Mars Orbiter Mission, was India's first interplanetary mission launched by ISRO on November 5, 2013. It reached Mars orbit on September 24, 2014, making India the first Asian country and the first country in the world to reach Mars orbit on its first attempt. The mission was notable for its remarkably low cost of about 450 crore rupees."),
    ("What are the contributions of ancient Indian scientists?", "Ancient Indian scientists made remarkable contributions. Aryabhata calculated the value of pi and explained that Earth rotates on its axis. Brahmagupta introduced the concept of zero and rules for arithmetic operations. Sushruta is known as the father of surgery for his work Sushruta Samhita. Charaka wrote the Charaka Samhita on medicine. Varahamihira made contributions to astronomy and astrology."),
    ("What is the Indian Institutes of Technology?", "The Indian Institutes of Technology, or IITs, are premier engineering and technology institutions in India. The first IIT was established at Kharagpur in 1951. There are now 23 IITs across India. They are autonomous public universities known for their rigorous entrance exam, JEE Advanced, and have produced many notable engineers, scientists, and entrepreneurs."),
]

# ---------------------------------------------------------------------------
# SSC GK: Miscellaneous
# ---------------------------------------------------------------------------
QA_PAIRS += [
    ("What is the highest civilian award in India?", "The Bharat Ratna is the highest civilian award in India. It is awarded for exceptional service in any field. Notable recipients include Dr. Rajendra Prasad, C. Rajagopalachari, Dr. S. Radhakrishnan, Jawaharlal Nehru, Lal Bahadur Shastri, Mother Teresa, APJ Abdul Kalam, and Sachin Tendulkar."),
    ("What are the major religions in India?", "India is a diverse country with many religions. Hinduism is the largest religion followed by about 80 percent of the population. Islam is the second largest. Other religions include Christianity, Sikhism, Buddhism, and Jainism. India is the birthplace of Hinduism, Buddhism, Jainism, and Sikhism. The Constitution guarantees freedom of religion to all citizens."),
    ("What are UNESCO World Heritage Sites in India?", "India has over 40 UNESCO World Heritage Sites. Famous ones include the Taj Mahal in Agra, the Red Fort in Delhi, Qutub Minar in Delhi, Ajanta and Ellora Caves in Maharashtra, Hampi in Karnataka, Khajuraho temples in Madhya Pradesh, Konark Sun Temple in Odisha, and the Western Ghats. These sites are recognized for their cultural or natural significance."),
    ("What is the Indian Railways?", "Indian Railways is one of the largest railway networks in the world, with over 68,000 kilometers of track. It was established in 1853 when the first train ran from Mumbai to Thane. Indian Railways carries over 8 billion passengers annually. It is the fourth largest railway network in the world and one of the biggest employers in the world."),
    ("What are the major dances of India?", "India has eight classical dance forms recognized by the Sangeet Natak Akademi. Bharatanatyam from Tamil Nadu, Kathak from North India, Kathakali from Kerala, Kuchipudi from Andhra Pradesh, Manipuri from Manipur, Mohiniyattam from Kerala, Odissi from Odisha, and Sattriya from Assam. Each has its own unique style, costumes, and music."),
    ("What are the major festivals of India?", "India celebrates many festivals reflecting its cultural diversity. Diwali is the festival of lights. Holi is the festival of colors. Eid marks the end of Ramadan for Muslims. Christmas celebrates the birth of Jesus Christ. Pongal and Makar Sankranti celebrate the harvest season. Navratri celebrates the goddess Durga. Baisakhi marks the Sikh New Year. These festivals bring people of all communities together."),
]


def format_qa(question, answer):
    return f"Question: {question}\nAnswer: {answer}\n"


def main():
    all_text = []
    for q, a in QA_PAIRS:
        all_text.append(format_qa(q, a))

    final_text = "\n".join(all_text)

    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "ncert_ssc_gk.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_text)

    size_kb = len(final_text) / 1024
    n_lines = final_text.count("\n")
    print(f"Dataset created: {output_path}")
    print(f"  Size: {size_kb:.0f} KB ({len(final_text):,} chars)")
    print(f"  Lines: {n_lines:,}")
    print(f"  Q&A pairs: {len(QA_PAIRS)}")
    print(f"  Categories: EVS, Science (6-8, 9-10, 11-12), Maths, History,")
    print(f"              Geography, Civics, States, Symbols, Dates, Economy,")
    print(f"              Personalities, Science & Tech, Miscellaneous")


if __name__ == "__main__":
    main()
