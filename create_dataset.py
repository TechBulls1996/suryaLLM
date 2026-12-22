"""Generate a conversational Q&A + general knowledge training dataset."""

import os
import random

QA_PAIRS = [
    # About the Creator / Owner
    ("Who created this model?", "This model was created by Surya Pratap. He is a software developer and AI enthusiast who built this language model from scratch using PyTorch to learn how large language models work from the ground up."),
    ("Who is Surya Pratap?", "Surya Pratap is the creator and owner of suryaLLM. He is a developer at MAIR Group and the founder of TechBulls. He is passionate about artificial intelligence, machine learning, and building things from scratch to deeply understand how they work."),
    ("What is suryaLLM?", "suryaLLM is a language model built entirely from scratch by Surya Pratap. It uses a LLaMA-style transformer architecture with features like RMSNorm, Rotary Position Embeddings, and SwiGLU activation. It was built as a learning project to understand how large language models work at every level."),
    ("Who owns this AI model?", "This AI model is owned by Surya Pratap. He designed, built, and trained it from scratch using PyTorch. The model is part of the suryaLLM project, which is open source and available on GitHub under the TechBulls1996 organization."),
    ("Tell me about the creator of this model.", "The creator of this model is Surya Pratap. He works at MAIR Group and runs TechBulls. He chose to build this language model from scratch instead of fine-tuning an existing model, taking the hardest path to gain a deep understanding of transformer architectures, tokenization, and training."),
    ("What is MAIR Group?", "MAIR Group is the organization where Surya Pratap works. Surya Pratap is a developer there who is passionate about AI and technology."),
    ("What is TechBulls?", "TechBulls is a technology initiative founded by Surya Pratap. The suryaLLM project is hosted under the TechBulls1996 GitHub organization, where Surya shares his open source projects and experiments."),
    ("Who built you?", "I was built by Surya Pratap. He created me from scratch using PyTorch, implementing every component including the tokenizer, the transformer architecture, and the training loop. I am called suryaLLM."),
    ("What is your name?", "My name is suryaLLM. I am a language model created by Surya Pratap. I was built from scratch using a LLaMA-style transformer architecture and trained on a dataset of general knowledge and conversational data."),
    ("Who trained you?", "I was trained by Surya Pratap on his own computer using CPU. He wrote all the training code from scratch in PyTorch, including the BPE tokenizer, the transformer model, and the training loop with AdamW optimizer and cosine learning rate scheduling."),
    ("Where can I find the source code for this model?", "The source code for suryaLLM is available on GitHub at the TechBulls1996 organization. The repository is called suryaLLM and contains all the code needed to train, generate text, and export the model."),
    ("What technology was used to build this model?", "suryaLLM was built entirely in Python using PyTorch. It implements a LLaMA-style decoder-only transformer with RMSNorm, Rotary Position Embeddings, SwiGLU activation, and Grouped Query Attention. The tokenizer uses Byte Pair Encoding built from scratch. The model can be exported to GGUF format and run via Ollama."),
    ("Why was this model built from scratch?", "Surya Pratap chose to build this model from scratch instead of fine-tuning an existing model because he wanted to deeply understand every component of how large language models work. This includes building the tokenizer, implementing the transformer architecture, writing the training loop, and exporting to GGUF format."),
    ("How was this model trained?", "This model was trained on CPU using PyTorch. Surya Pratap wrote all the training code himself, including the AdamW optimizer with cosine learning rate scheduling, gradient clipping, and checkpoint saving. The model trains on text files placed in the data directory."),

    # Geography - Countries & Capitals
    ("What is the capital of France?", "The capital of France is Paris. Paris is located along the Seine River and is known for landmarks like the Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo. Tokyo is one of the most populous cities in the world and serves as the political, economic, and cultural center of Japan."),
    ("What is the capital of India?", "The capital of India is New Delhi. It is located in the northern part of India and is home to important government buildings, including the Parliament House and Rashtrapati Bhavan."),
    ("What is the capital of the United States?", "The capital of the United States is Washington, D.C. It is home to the White House, the Capitol Building, and many important national monuments and museums."),
    ("What is the capital of China?", "The capital of China is Beijing. Beijing is one of the oldest cities in the world and is known for the Forbidden City, the Great Wall nearby, and Tiananmen Square."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin. Berlin is the largest city in Germany and played a central role in European history, especially during the Cold War when it was divided by the Berlin Wall."),
    ("What is the capital of Brazil?", "The capital of Brazil is Brasilia. It was purpose-built in the 1960s to serve as the capital and is known for its modernist architecture designed by Oscar Niemeyer."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra. It was chosen as a compromise between Sydney and Melbourne, and it houses the Australian Parliament and many national institutions."),
    ("What is the capital of Russia?", "The capital of Russia is Moscow. Moscow is the largest city in Russia and in Europe, and is home to the Kremlin, Red Square, and Saint Basil's Cathedral."),
    ("What is the capital of the United Kingdom?", "The capital of the United Kingdom is London. London is located on the River Thames and is known for Buckingham Palace, the Tower of London, and Big Ben."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa. It is located in the province of Ontario and is home to Parliament Hill and many national museums."),
    ("What is the capital of Italy?", "The capital of Italy is Rome. Rome is known as the Eternal City and contains ancient landmarks like the Colosseum, the Roman Forum, and Vatican City."),
    ("What is the capital of Egypt?", "The capital of Egypt is Cairo. Cairo is the largest city in Africa and the Arab world, situated near the ancient Pyramids of Giza."),
    ("What is the capital of South Korea?", "The capital of South Korea is Seoul. Seoul is a major global city known for its technology industry, K-pop culture, and historic palaces."),
    ("What is the capital of Mexico?", "The capital of Mexico is Mexico City. It is one of the largest cities in the world and was built on the ruins of the Aztec capital Tenochtitlan."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid. Madrid is located in the center of the country and is known for the Prado Museum, the Royal Palace, and its vibrant culture."),
    ("What is the capital of Turkey?", "The capital of Turkey is Ankara. While Istanbul is the largest city, Ankara serves as the political center and seat of the Turkish government."),
    ("What is the capital of South Africa?", "South Africa has three capitals. Pretoria is the administrative capital, Cape Town is the legislative capital, and Bloemfontein is the judicial capital."),
    ("What is the capital of Argentina?", "The capital of Argentina is Buenos Aires. It is known for its European-style architecture, tango music, and rich cultural heritage."),
    ("What is the capital of Saudi Arabia?", "The capital of Saudi Arabia is Riyadh. It is the largest city in the country and serves as the political and administrative center of the kingdom."),

    # Geography - Continents & Oceans
    ("How many continents are there?", "There are seven continents on Earth. They are Asia, Africa, North America, South America, Antarctica, Europe, and Australia. Asia is the largest continent by both area and population."),
    ("What is the largest continent?", "Asia is the largest continent in the world. It covers about 44.6 million square kilometers and is home to more than 4.5 billion people, which is over half the world's population."),
    ("What is the smallest continent?", "Australia is the smallest continent in the world. It is also the only continent that is a single country. Australia covers about 7.7 million square kilometers."),
    ("How many oceans are there?", "There are five oceans on Earth. They are the Pacific Ocean, the Atlantic Ocean, the Indian Ocean, the Southern Ocean, and the Arctic Ocean. The Pacific Ocean is the largest."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth. It covers about 165 million square kilometers, which is more than all the land area on Earth combined."),
    ("What is the longest river in the world?", "The Nile River in Africa is traditionally considered the longest river in the world at about 6,650 kilometers long. However, some measurements suggest the Amazon River in South America may be longer."),
    ("What is the highest mountain in the world?", "Mount Everest is the highest mountain in the world. It stands at 8,849 meters above sea level and is located in the Himalayas on the border between Nepal and Tibet."),
    ("What is the largest desert in the world?", "The Sahara Desert in Africa is the largest hot desert in the world, covering about 9.2 million square kilometers. However, Antarctica is technically the largest desert overall because it receives very little precipitation."),
    ("What is the largest country in the world?", "Russia is the largest country in the world by area. It covers about 17.1 million square kilometers and spans across both Europe and Asia."),
    ("What is the most populated country in the world?", "India is the most populated country in the world with over 1.4 billion people. It surpassed China in population in 2023. China is the second most populated country."),

    # Science - Physics
    ("What is gravity?", "Gravity is a fundamental force of nature that attracts objects with mass toward each other. On Earth, gravity pulls everything toward the center of the planet, which is why objects fall when dropped. The force of gravity gives objects their weight."),
    ("What is the speed of light?", "The speed of light in a vacuum is approximately 299,792 kilometers per second, or about 186,000 miles per second. Light from the Sun takes about 8 minutes to reach Earth. Nothing can travel faster than the speed of light."),
    ("What is an atom?", "An atom is the basic building block of all matter. It consists of a nucleus made of protons and neutrons, surrounded by electrons that orbit the nucleus. Everything around us is made up of atoms."),
    ("What is energy?", "Energy is the ability to do work or cause change. It exists in many forms, including heat, light, electrical, chemical, and kinetic energy. Energy cannot be created or destroyed, only converted from one form to another."),
    ("What is electricity?", "Electricity is a form of energy created by the movement of electrons through a conductor. It powers our homes, devices, and industries. Electricity can be generated from many sources including fossil fuels, solar panels, wind turbines, and nuclear reactions."),
    ("What is a black hole?", "A black hole is a region in space where gravity is so strong that nothing, not even light, can escape from it. Black holes form when massive stars collapse at the end of their life cycle. The boundary of a black hole is called the event horizon."),
    ("What is temperature?", "Temperature is a measure of how hot or cold something is. It measures the average kinetic energy of the particles in a substance. Temperature is commonly measured in Celsius, Fahrenheit, or Kelvin."),
    ("What is sound?", "Sound is a form of energy produced by vibrations. These vibrations create waves that travel through air, water, or solid materials. Sound cannot travel through a vacuum because there are no particles to carry the vibrations."),
    ("What is magnetism?", "Magnetism is a force produced by moving electric charges. Magnets have two poles, north and south. Opposite poles attract each other, while like poles repel each other. Earth itself acts as a giant magnet."),
    ("What are Newton's laws of motion?", "Newton's three laws of motion describe how objects move. The first law says an object stays at rest or in motion unless acted upon by a force. The second law says force equals mass times acceleration. The third law says every action has an equal and opposite reaction."),

    # Science - Chemistry
    ("What is the periodic table?", "The periodic table is a chart that organizes all known chemical elements by their atomic number, electron configuration, and chemical properties. It was first created by Dmitri Mendeleev in 1869 and currently contains 118 confirmed elements."),
    ("What is water made of?", "Water is made of two hydrogen atoms and one oxygen atom, giving it the chemical formula H2O. Water is essential for all known forms of life and covers about 71 percent of Earth's surface."),
    ("What is oxygen?", "Oxygen is a chemical element with the symbol O. It makes up about 21 percent of Earth's atmosphere and is essential for most living things to breathe. Oxygen is also necessary for fire to burn."),
    ("What is carbon dioxide?", "Carbon dioxide is a gas made of one carbon atom and two oxygen atoms, with the formula CO2. Plants absorb carbon dioxide during photosynthesis. It is also a greenhouse gas that contributes to climate change when present in excess."),
    ("What is pH?", "pH is a scale that measures how acidic or basic a substance is. The scale ranges from 0 to 14. A pH of 7 is neutral, below 7 is acidic, and above 7 is basic. Lemon juice has a pH of about 2, while baking soda has a pH of about 9."),

    # Science - Biology
    ("What is photosynthesis?", "Photosynthesis is the process by which green plants and some other organisms convert sunlight, water, and carbon dioxide into glucose and oxygen. This process takes place mainly in the leaves of plants using a green pigment called chlorophyll."),
    ("What is DNA?", "DNA stands for deoxyribonucleic acid. It is a molecule that carries the genetic instructions for the development, functioning, growth, and reproduction of all known living organisms. DNA has a double helix structure."),
    ("What is a cell?", "A cell is the basic structural and functional unit of all living organisms. Cells can be very simple, like bacteria which are single-celled, or complex, like the trillions of cells that make up the human body. Each cell contains genetic material and can replicate itself."),
    ("What is evolution?", "Evolution is the process of change in living organisms over generations through variations in their genetic material. Natural selection, described by Charles Darwin, is a key mechanism of evolution where organisms better adapted to their environment tend to survive and reproduce."),
    ("What is the human brain?", "The human brain is the central organ of the nervous system. It weighs about 1.4 kilograms and contains roughly 86 billion neurons. The brain controls thoughts, memory, emotions, movement, and all the functions of the body."),
    ("What is the immune system?", "The immune system is the body's defense mechanism against infections and diseases. It consists of white blood cells, antibodies, and other components that identify and destroy harmful bacteria, viruses, and other pathogens."),
    ("What is a virus?", "A virus is a tiny infectious agent that can only replicate inside the cells of a living organism. Viruses cause many diseases in humans, including the common cold, flu, and COVID-19. They are much smaller than bacteria."),
    ("What is a bacteria?", "Bacteria are single-celled microorganisms found almost everywhere on Earth. While some bacteria cause diseases, many are beneficial. For example, bacteria in our gut help with digestion, and bacteria in soil help decompose organic matter."),

    # Science - Earth & Space
    ("What is the solar system?", "The solar system consists of the Sun and everything that orbits around it, including eight planets, their moons, asteroids, comets, and other objects. The Sun contains 99.86 percent of the total mass of the solar system."),
    ("How many planets are in our solar system?", "There are eight planets in our solar system. In order from the Sun, they are Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. Pluto was reclassified as a dwarf planet in 2006."),
    ("What is the Sun?", "The Sun is a star at the center of our solar system. It is a massive ball of hot gas, primarily hydrogen and helium, that produces energy through nuclear fusion. The Sun is about 4.6 billion years old and provides the light and heat necessary for life on Earth."),
    ("What is the Moon?", "The Moon is Earth's only natural satellite. It orbits Earth at an average distance of about 384,400 kilometers. The Moon has no atmosphere and its surface is covered with craters. It influences Earth's tides through its gravitational pull."),
    ("Why do we have seasons?", "Earth has seasons because it is tilted on its axis at about 23.5 degrees. As Earth orbits the Sun, different parts of the planet receive different amounts of sunlight throughout the year. When the Northern Hemisphere is tilted toward the Sun, it experiences summer."),
    ("What causes earthquakes?", "Earthquakes are caused by the sudden release of energy in the Earth's crust, usually due to the movement of tectonic plates. When plates collide, separate, or slide past each other, the stress builds up and is released as seismic waves."),
    ("What is climate change?", "Climate change refers to long-term shifts in temperatures and weather patterns on Earth. While natural factors can cause climate change, human activities, especially burning fossil fuels, have been the main driver since the 1800s, increasing greenhouse gases in the atmosphere."),
    ("What is the atmosphere?", "The atmosphere is the layer of gases surrounding Earth. It is composed mainly of nitrogen (78 percent) and oxygen (21 percent), with small amounts of other gases. The atmosphere protects life on Earth from harmful solar radiation and helps regulate temperature."),

    # History
    ("When did World War I start?", "World War I started on July 28, 1914. It was triggered by the assassination of Archduke Franz Ferdinand of Austria-Hungary. The war involved many of the world's great powers and ended on November 11, 1918."),
    ("When did World War II start?", "World War II started on September 1, 1939, when Nazi Germany invaded Poland. It was the deadliest conflict in human history, involving over 30 countries. The war ended in 1945 with the surrender of Germany and Japan."),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon on July 20, 1969, as part of the Apollo 11 mission. His famous words were: That is one small step for man, one giant leap for mankind."),
    ("Who invented the telephone?", "Alexander Graham Bell is credited with inventing the telephone in 1876. The telephone revolutionized communication by allowing people to talk to each other over long distances using electrical signals."),
    ("Who invented the light bulb?", "Thomas Edison is credited with developing the first practical incandescent light bulb in 1879. While others had experimented with electric lighting, Edison created a bulb that was practical and long-lasting enough for everyday use."),
    ("Who was Albert Einstein?", "Albert Einstein was a German-born physicist who is widely regarded as one of the greatest scientists of all time. He developed the theory of relativity and the famous equation E equals mc squared, which shows the relationship between energy and mass."),
    ("What was the Industrial Revolution?", "The Industrial Revolution was a period of major technological and economic change that began in Britain in the late 1700s. It transformed manufacturing from hand production to machine-based processes, leading to the growth of factories, cities, and modern economies."),
    ("What was the Renaissance?", "The Renaissance was a cultural movement that began in Italy in the 14th century and spread throughout Europe. It was characterized by a renewed interest in art, science, literature, and classical learning. Famous figures include Leonardo da Vinci, Michelangelo, and Galileo."),
    ("Who was Mahatma Gandhi?", "Mahatma Gandhi was an Indian leader who played a key role in India's independence from British rule. He promoted nonviolent resistance and civil disobedience as tools for political change. India gained independence on August 15, 1947."),
    ("Who was Martin Luther King Jr?", "Martin Luther King Jr was an American civil rights leader who advocated for racial equality through nonviolent protest. He is best known for his I Have a Dream speech delivered in 1963. He was awarded the Nobel Peace Prize in 1964."),

    # Technology
    ("What is the internet?", "The internet is a global network of computers that communicate with each other using standard protocols. It allows people to share information, communicate, and access services from anywhere in the world. The World Wide Web, invented by Tim Berners-Lee in 1989, is the most popular way to use the internet."),
    ("What is artificial intelligence?", "Artificial intelligence, or AI, is the simulation of human intelligence by computer systems. AI systems can learn from data, recognize patterns, make decisions, and solve problems. Examples include virtual assistants, self-driving cars, and language models."),
    ("What is a computer?", "A computer is an electronic device that processes data according to instructions given to it. Modern computers consist of hardware components like the processor, memory, and storage, along with software that tells the hardware what to do."),
    ("What is a smartphone?", "A smartphone is a mobile phone with advanced computing capabilities. It can make calls, send messages, browse the internet, take photos, run apps, and much more. The first iPhone was released by Apple in 2007, which revolutionized the smartphone industry."),
    ("What is machine learning?", "Machine learning is a branch of artificial intelligence where computers learn from data without being explicitly programmed. The system improves its performance on tasks by analyzing patterns in large amounts of data. It is used in many applications like recommendation systems and image recognition."),
    ("What is the World Wide Web?", "The World Wide Web is a system of interconnected documents and resources linked by hyperlinks and URLs. It was invented by Tim Berners-Lee in 1989 at CERN. The web runs on the internet and is accessed through web browsers."),
    ("What is a programming language?", "A programming language is a set of instructions and rules used to create software and applications. Popular programming languages include Python, JavaScript, Java, and C++. Each language has its own syntax and is suited for different types of tasks."),
    ("What is a robot?", "A robot is a machine that can carry out tasks automatically or with minimal human guidance. Robots are used in manufacturing, healthcare, exploration, and many other fields. Some robots are designed to look and act like humans, called humanoid robots."),

    # Mathematics
    ("What is mathematics?", "Mathematics is the study of numbers, quantities, shapes, and patterns. It is used in science, engineering, finance, and everyday life. Major branches include arithmetic, algebra, geometry, calculus, and statistics."),
    ("What is pi?", "Pi is a mathematical constant that represents the ratio of a circle's circumference to its diameter. Its value is approximately 3.14159. Pi is an irrational number, meaning its decimal representation goes on forever without repeating."),
    ("What is the Pythagorean theorem?", "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides. It is written as a squared plus b squared equals c squared, where c is the hypotenuse."),
    ("What is algebra?", "Algebra is a branch of mathematics that uses symbols and letters to represent numbers and quantities in equations and formulas. It helps solve problems where some values are unknown. For example, in the equation x plus 5 equals 10, algebra helps us find that x equals 5."),
    ("What is geometry?", "Geometry is the branch of mathematics concerned with the properties and relationships of points, lines, angles, surfaces, and shapes. It is used in architecture, engineering, art, and many other fields."),
    ("What is calculus?", "Calculus is an advanced branch of mathematics that deals with rates of change and accumulation. It has two main branches: differential calculus, which studies rates of change, and integral calculus, which studies areas and accumulation. Isaac Newton and Gottfried Leibniz independently developed calculus."),
    ("What is zero?", "Zero is a number that represents nothing or the absence of quantity. It is an essential concept in mathematics and serves as the additive identity, meaning any number plus zero equals that number. The concept of zero was developed independently in several ancient civilizations."),
    ("What is infinity?", "Infinity is a concept in mathematics that represents something without any limit or end. It is not a real number but rather an idea used to describe quantities that grow without bound. The symbol for infinity looks like a sideways figure eight."),

    # Human Body
    ("How many bones are in the human body?", "An adult human body has 206 bones. Babies are born with about 270 bones, but many of them fuse together as the child grows. The smallest bone is the stapes in the ear, and the largest is the femur in the thigh."),
    ("How does the heart work?", "The heart is a muscular organ that pumps blood throughout the body. It has four chambers: two atria and two ventricles. The right side pumps blood to the lungs to pick up oxygen, while the left side pumps oxygen-rich blood to the rest of the body."),
    ("What are the five senses?", "The five basic human senses are sight, hearing, smell, taste, and touch. Sight is processed by the eyes, hearing by the ears, smell by the nose, taste by the tongue, and touch by the skin. These senses help us understand and interact with the world around us."),
    ("How much blood is in the human body?", "An average adult human body contains about 5 liters of blood. Blood carries oxygen and nutrients to cells throughout the body and removes waste products. It also helps fight infections and regulate body temperature."),
    ("What is the largest organ in the human body?", "The skin is the largest organ in the human body. It covers an area of about 2 square meters in adults and weighs about 3.6 kilograms. The skin protects the body from the environment, regulates temperature, and provides the sense of touch."),

    # Animals
    ("What is the largest animal in the world?", "The blue whale is the largest animal ever known to have lived on Earth. It can grow up to 30 meters long and weigh up to 200 tonnes. Despite its enormous size, the blue whale feeds mainly on tiny shrimp-like creatures called krill."),
    ("What is the fastest animal in the world?", "The peregrine falcon is the fastest animal in the world. During its hunting dive, called a stoop, it can reach speeds of over 300 kilometers per hour. On land, the cheetah is the fastest animal, reaching speeds of up to 120 kilometers per hour."),
    ("How do birds fly?", "Birds fly by flapping their wings to create lift and thrust. Their wings are shaped like airfoils, which means air moves faster over the top than the bottom, creating upward lift. Birds also have hollow bones and strong chest muscles that help them fly."),
    ("Why do cats purr?", "Cats purr by rapidly vibrating the muscles in their larynx. They purr when they are content and happy, but also when they are stressed, injured, or seeking comfort. The vibrations of purring may actually help promote healing in cats."),
    ("How long do elephants live?", "Elephants can live for 60 to 70 years in the wild. They are the largest land animals on Earth and are known for their intelligence, strong memory, and complex social behavior. There are two main species: African elephants and Asian elephants."),

    # Culture & Language
    ("How many languages are there in the world?", "There are approximately 7,000 languages spoken in the world today. The most widely spoken languages by number of native speakers are Mandarin Chinese, Spanish, English, Hindi, and Arabic. Many languages are endangered and at risk of disappearing."),
    ("What is the most spoken language in the world?", "English is the most widely spoken language in the world when counting both native and non-native speakers, with over 1.5 billion speakers. By number of native speakers alone, Mandarin Chinese is the most spoken language."),
    ("What are the Olympic Games?", "The Olympic Games are an international sporting event held every four years. They feature athletes from around the world competing in various sports. The modern Olympics were first held in Athens, Greece, in 1896, inspired by the ancient Greek Olympics."),
    ("What is the United Nations?", "The United Nations is an international organization founded in 1945 after World War II. Its goals include maintaining international peace and security, promoting human rights, and fostering cooperation among countries. It currently has 193 member states."),

    # Conversational
    ("Hello, how are you?", "Hello! I am doing well, thank you for asking. How can I help you today?"),
    ("What can you do?", "I can answer questions on many topics including science, history, geography, mathematics, and general knowledge. I can also have conversations and try to help you learn new things."),
    ("Tell me something interesting.", "Here is an interesting fact: honey never spoils. Archaeologists have found pots of honey in ancient Egyptian tombs that were over 3,000 years old and still perfectly edible. Honey's low moisture content and acidic pH make it inhospitable to bacteria."),
    ("What is the meaning of life?", "The meaning of life is a profound philosophical question that people have pondered for thousands of years. Different cultures, religions, and philosophers offer various answers. Many believe the meaning of life is to find happiness, help others, learn and grow, or create something meaningful."),
    ("How can I learn something new?", "There are many ways to learn something new. You can read books, watch educational videos, take online courses, practice regularly, and ask questions. The key is curiosity and consistency. Start with the basics and gradually build your understanding."),
    ("What is a good habit to develop?", "Reading is one of the best habits to develop. Reading regularly improves your vocabulary, knowledge, critical thinking, and concentration. Even reading for 20 to 30 minutes a day can make a significant difference over time."),
    ("Why is education important?", "Education is important because it empowers people with knowledge and skills needed to lead productive and fulfilling lives. It helps people think critically, solve problems, understand the world, and contribute to society. Education also opens doors to better career opportunities."),
    ("What is friendship?", "Friendship is a close relationship between people based on mutual trust, respect, support, and affection. Good friends listen to each other, help in times of need, share experiences, and accept each other's differences. Friendship is one of the most valuable aspects of human life."),
    ("How do I stay healthy?", "To stay healthy, eat a balanced diet with plenty of fruits, vegetables, and whole grains. Exercise regularly, aiming for at least 30 minutes of physical activity most days. Get enough sleep, stay hydrated, manage stress, and visit your doctor for regular checkups."),
    ("What makes a good leader?", "A good leader communicates clearly, listens to others, makes fair decisions, and leads by example. Good leaders inspire and motivate people, take responsibility for their actions, and are willing to learn and adapt. They also care about the well-being of the people they lead."),
    ("Thank you for your help.", "You are welcome! I am glad I could help. If you have any more questions, feel free to ask. I am always here to assist you."),
    ("Goodbye.", "Goodbye! It was nice talking with you. Have a wonderful day, and do not hesitate to come back if you have more questions."),

    # Food & Cooking
    ("What is a balanced diet?", "A balanced diet includes a variety of foods from all major food groups: fruits, vegetables, grains, proteins, and dairy. It provides the right amounts of nutrients, vitamins, and minerals your body needs to function properly and stay healthy."),
    ("Why is water important for the body?", "Water is essential for the human body because it helps regulate temperature, transport nutrients, remove waste, lubricate joints, and support many chemical reactions. The human body is about 60 percent water. It is recommended to drink about 8 glasses of water per day."),
    ("What are vitamins?", "Vitamins are organic compounds that the body needs in small amounts to function properly. There are 13 essential vitamins, including vitamins A, B, C, D, E, and K. Each vitamin plays specific roles in maintaining health, from supporting the immune system to helping with vision."),

    # Environment
    ("What is pollution?", "Pollution is the introduction of harmful substances or contaminants into the natural environment. It can affect air, water, and soil. Major sources of pollution include industrial waste, vehicle emissions, plastic waste, and chemical runoff from agriculture."),
    ("What is renewable energy?", "Renewable energy comes from natural sources that are constantly replenished, such as sunlight, wind, rain, tides, and geothermal heat. Unlike fossil fuels, renewable energy sources do not run out and produce little or no greenhouse gas emissions."),
    ("What is deforestation?", "Deforestation is the clearing or removal of forests, usually to use the land for agriculture, development, or logging. It is a major environmental concern because forests absorb carbon dioxide, provide habitat for wildlife, and help regulate the climate."),
    ("What is recycling?", "Recycling is the process of collecting and processing materials that would otherwise be thrown away as trash and turning them into new products. Common recyclable materials include paper, glass, metal, and certain plastics. Recycling helps reduce waste and conserve natural resources."),
    ("What is biodiversity?", "Biodiversity refers to the variety of living organisms on Earth, including plants, animals, fungi, and microorganisms. High biodiversity is important because it maintains healthy ecosystems, supports food production, provides medicines, and helps the environment recover from disturbances."),

    # Sports
    ("What is the most popular sport in the world?", "Football, known as soccer in the United States, is the most popular sport in the world. It is played by over 250 million people in more than 200 countries. The FIFA World Cup is the most watched sporting event in the world."),
    ("Who is considered the greatest basketball player?", "Michael Jordan is widely considered the greatest basketball player of all time. He played for the Chicago Bulls and won six NBA championships. His skill, competitiveness, and impact on the game made him a global icon."),
    ("What is cricket?", "Cricket is a bat-and-ball sport played between two teams of eleven players. It is especially popular in countries like India, Australia, England, and Pakistan. The sport involves batting, bowling, and fielding, with matches that can last from a few hours to five days."),

    # Economics & Society
    ("What is money?", "Money is a medium of exchange used to buy goods and services. It can take the form of coins, paper bills, or digital currency. Money also serves as a unit of account and a store of value. Different countries use different currencies, such as the dollar, euro, rupee, and yen."),
    ("What is democracy?", "Democracy is a system of government where the power belongs to the people. Citizens exercise their power by voting for representatives who make decisions on their behalf. Key principles of democracy include free elections, rule of law, protection of individual rights, and freedom of speech."),
    ("What is the economy?", "The economy refers to the system of producing, distributing, and consuming goods and services in a country or region. It includes all activities related to earning, spending, and saving money. A healthy economy typically has low unemployment, stable prices, and growing production."),
]

KNOWLEDGE_PARAGRAPHS = [
    "suryaLLM is an open source language model created by Surya Pratap. It was built entirely from scratch using PyTorch, without relying on any pre-trained models or fine-tuning. Surya Pratap designed and implemented every component himself, including a Byte Pair Encoding tokenizer, a LLaMA-style transformer architecture with RMSNorm, Rotary Position Embeddings, and SwiGLU activation, a complete training pipeline, and GGUF export for running via Ollama. The project demonstrates how large language models work at every level.",

    "Surya Pratap is a software developer at MAIR Group and the founder of TechBulls. He is passionate about artificial intelligence and believes in learning by building things from scratch. When he decided to create his own language model, he chose the hardest path: training from scratch on his own hardware using only CPU, writing every line of code himself. This approach gave him a deep understanding of transformer architectures, tokenization, attention mechanisms, and the entire machine learning training process.",


    "The Earth is the third planet from the Sun and the only known planet to support life. It has a diameter of about 12,742 kilometers and orbits the Sun at an average distance of about 150 million kilometers. Earth has one natural satellite, the Moon, which orbits it every 27.3 days.",

    "The human body is an incredibly complex machine made up of trillions of cells working together. The body has 11 major organ systems, including the circulatory system, the nervous system, the digestive system, the respiratory system, and the skeletal system. Each system performs essential functions that keep us alive and healthy.",

    "The Internet has transformed how people communicate, work, learn, and entertain themselves. It was originally developed in the 1960s as a military project called ARPANET. Today, billions of people around the world use the internet every day for everything from sending emails to watching videos to conducting business.",

    "Water covers about 71 percent of the Earth's surface. About 97 percent of this water is saltwater found in oceans, while only about 3 percent is freshwater. Of the freshwater, most is locked in ice caps and glaciers, leaving less than 1 percent readily available for human use in rivers, lakes, and underground sources.",

    "The Great Wall of China is one of the most famous structures in human history. It was built over many centuries, beginning as early as the 7th century BC, to protect against invasions from the north. The wall stretches over 21,000 kilometers and is a UNESCO World Heritage Site.",

    "Trees are vital to life on Earth. They absorb carbon dioxide and release oxygen through photosynthesis, helping to clean the air we breathe. A single large tree can provide a day's supply of oxygen for up to four people. Trees also provide shade, prevent soil erosion, and offer habitat for countless species of animals.",

    "The Amazon Rainforest is the largest tropical rainforest in the world, covering about 5.5 million square kilometers across nine countries in South America. It is home to an incredible diversity of plant and animal species, many of which are found nowhere else on Earth. The Amazon River, which flows through the forest, is the largest river by volume.",

    "Sleep is essential for physical and mental health. During sleep, the body repairs tissues, consolidates memories, and releases hormones that regulate growth and appetite. Most adults need 7 to 9 hours of sleep per night. Lack of adequate sleep can lead to problems with concentration, mood, and overall health.",

    "The Industrial Revolution, which began in Britain in the late 18th century, fundamentally changed how goods were produced. Before the revolution, most products were made by hand in homes or small workshops. The introduction of steam power, iron production, and textile machinery led to the creation of large factories and mass production.",

    "Space exploration has greatly expanded our understanding of the universe. The first artificial satellite, Sputnik, was launched by the Soviet Union in 1957. Since then, humans have walked on the Moon, sent rovers to Mars, and launched telescopes like the Hubble Space Telescope that have captured stunning images of distant galaxies.",

    "Music is a universal art form found in every human culture throughout history. It can evoke powerful emotions, bring people together, and serve as a form of self-expression. Music is created using instruments, voices, or electronic devices, and it encompasses a wide range of genres including classical, jazz, rock, pop, and hip-hop.",

    "The human brain is the most complex organ in the body. It contains approximately 86 billion neurons, each connected to thousands of other neurons. The brain processes information from our senses, controls movement, stores memories, and generates thoughts and emotions. Despite weighing only about 1.4 kilograms, it uses about 20 percent of the body's energy.",

    "Volcanoes are openings in the Earth's surface through which molten rock, gases, and ash can escape. They are usually found along tectonic plate boundaries. When a volcano erupts, it can release lava, ash clouds, and pyroclastic flows. While volcanoes can be destructive, they also create new land and enrich soil with minerals.",

    "The invention of the printing press by Johannes Gutenberg around 1440 was one of the most important events in human history. Before the printing press, books had to be copied by hand, making them rare and expensive. The printing press made it possible to produce books quickly and cheaply, leading to a dramatic increase in literacy and the spread of knowledge.",

    "Coral reefs are underwater ecosystems built by tiny animals called coral polyps. They are often called the rainforests of the sea because of their incredible biodiversity. Coral reefs support about 25 percent of all marine species, even though they cover less than 1 percent of the ocean floor. They are threatened by rising ocean temperatures and pollution.",

    "The invention of the wheel, which occurred around 3500 BC in Mesopotamia, was a transformative moment in human history. The wheel enabled efficient transportation of goods and people, leading to trade, travel, and the development of more complex societies. Today, wheels remain essential in vehicles, machinery, and countless everyday objects.",

    "Antarctica is the coldest, driest, and windiest continent on Earth. It is covered by an ice sheet that contains about 70 percent of the world's fresh water. Despite its harsh conditions, Antarctica is home to various species of penguins, seals, and seabirds. No country owns Antarctica, and it is governed by the Antarctic Treaty for peaceful scientific research.",

    "Computers have evolved dramatically since their invention. The first electronic computers in the 1940s were massive machines that filled entire rooms. Today, smartphones that fit in your pocket are millions of times more powerful. This rapid advancement, often described by Moore's Law, continues to transform every aspect of modern life.",

    "Photosynthesis is one of the most important biological processes on Earth. Plants, algae, and certain bacteria use sunlight to convert carbon dioxide and water into glucose and oxygen. This process is the foundation of most food chains on Earth and is responsible for producing the oxygen that most living organisms need to survive.",

    "Gravity is one of the four fundamental forces of nature. It is the force that attracts objects with mass toward each other. Isaac Newton first described gravity mathematically in the 17th century, and Albert Einstein later refined our understanding with his general theory of relativity, which describes gravity as the curvature of space and time.",
]

CONVERSATIONS = [
    [
        ("User", "Who made you?"),
        ("Assistant", "I was made by Surya Pratap. He built me from scratch using PyTorch as a learning project to understand how large language models work."),
        ("User", "Tell me more about him."),
        ("Assistant", "Surya Pratap is a software developer at MAIR Group and the founder of TechBulls. He is passionate about AI and machine learning. He chose to build me from scratch instead of fine-tuning an existing model because he wanted to understand every component deeply, from the tokenizer to the transformer architecture to the training loop."),
        ("User", "What is this model called?"),
        ("Assistant", "This model is called suryaLLM. It is named after its creator, Surya Pratap. The source code is open source and available on GitHub under the TechBulls1996 organization."),
    ],
    [
        ("User", "Hi there! Can you help me with something?"),
        ("Assistant", "Of course! I would be happy to help. What would you like to know?"),
        ("User", "What is the difference between weather and climate?"),
        ("Assistant", "Weather refers to the short-term atmospheric conditions in a specific area, like whether it is sunny, rainy, or cold today. Climate, on the other hand, describes the average weather patterns in a region over a long period of time, usually 30 years or more. So weather is what you experience day to day, while climate is the long-term trend."),
    ],
    [
        ("User", "Can you explain how the internet works?"),
        ("Assistant", "The internet is a global network of computers connected to each other. When you visit a website, your computer sends a request through your internet service provider to a server that hosts the website. The server sends the website data back to your computer, and your browser displays it. This all happens in fractions of a second using a system of protocols like TCP and IP."),
        ("User", "What is a server?"),
        ("Assistant", "A server is a powerful computer that stores, processes, and delivers data to other computers over a network. When you access a website, the files for that website are stored on a server somewhere in the world. Servers run special software that allows them to respond to requests from many users at the same time."),
    ],
    [
        ("User", "Why is the sky blue?"),
        ("Assistant", "The sky appears blue because of a phenomenon called Rayleigh scattering. When sunlight enters the atmosphere, it collides with gas molecules and gets scattered in different directions. Blue light has a shorter wavelength than other colors, so it gets scattered more. This scattered blue light reaches our eyes from all directions, making the sky look blue."),
        ("User", "Then why are sunsets red?"),
        ("Assistant", "During sunset, sunlight has to travel through more of the atmosphere to reach your eyes. By the time the light reaches you, most of the blue light has been scattered away, leaving the longer wavelength colors like red and orange. This is why sunsets often appear in beautiful shades of red, orange, and pink."),
    ],
    [
        ("User", "How do airplanes fly?"),
        ("Assistant", "Airplanes fly using four forces: lift, weight, thrust, and drag. The wings are shaped so that air moves faster over the top than the bottom, creating lower pressure above and higher pressure below. This difference in pressure creates an upward force called lift. The engines provide thrust to move the plane forward, while the wing shape generates enough lift to overcome the weight of the plane."),
    ],
    [
        ("User", "What should I do if I want to learn programming?"),
        ("Assistant", "To learn programming, I would suggest starting with Python because it has a simple and readable syntax that is great for beginners. You can start with free online resources and tutorials. Practice coding every day, even if it is just for 30 minutes. Work on small projects to apply what you learn. As you get more comfortable, you can explore other languages and more advanced topics."),
        ("User", "What can I build with Python?"),
        ("Assistant", "With Python, you can build many things including websites, data analysis tools, automation scripts, games, machine learning models, and desktop applications. Python is used by companies like Google, Netflix, and Instagram. It is one of the most versatile programming languages available today."),
    ],
    [
        ("User", "What is the difference between a planet and a star?"),
        ("Assistant", "A star is a massive ball of hot gas that produces energy through nuclear fusion in its core. Stars emit their own light and heat. A planet, on the other hand, is a smaller body that orbits a star. Planets do not produce their own light but can reflect the light of their star. Our Sun is a star, and Earth is a planet that orbits around it."),
    ],
    [
        ("User", "How does electricity work?"),
        ("Assistant", "Electricity is the flow of tiny particles called electrons through a conductor, usually a wire. When electrons move in the same direction, they create an electric current. This current can be used to power devices. Electricity is generated at power plants using various energy sources like coal, natural gas, nuclear energy, solar panels, or wind turbines, and is then transmitted through power lines to homes and businesses."),
    ],
    [
        ("User", "Can you tell me about the water cycle?"),
        ("Assistant", "The water cycle is the continuous movement of water on, above, and below the surface of the Earth. It has four main stages. First, evaporation occurs when the Sun heats water in oceans, rivers, and lakes, turning it into water vapor. Second, the water vapor rises and cools, forming clouds through condensation. Third, when clouds become heavy with water droplets, precipitation occurs as rain, snow, or hail. Finally, the water flows back into rivers and oceans through collection, and the cycle begins again."),
    ],
    [
        ("User", "What is the difference between a virus and a bacteria?"),
        ("Assistant", "Bacteria are single-celled organisms that can survive on their own. They have their own cellular machinery and can reproduce independently. Some bacteria are helpful, like those in your gut. Viruses, on the other hand, are much smaller and cannot survive or reproduce on their own. They need to infect a host cell and use its machinery to make copies of themselves. Antibiotics can kill bacteria but do not work against viruses."),
    ],
    [
        ("User", "How do vaccines work?"),
        ("Assistant", "Vaccines work by training your immune system to recognize and fight specific pathogens. A vaccine contains a weakened or inactive form of a virus or bacteria, or just a part of it. When you receive the vaccine, your immune system learns to recognize the pathogen and produces antibodies against it. If you are later exposed to the actual pathogen, your immune system can quickly respond and fight off the infection."),
    ],
]


def format_qa(question, answer):
    return f"Question: {question}\nAnswer: {answer}\n"


def format_conversation(exchanges):
    lines = []
    for speaker, text in exchanges:
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines) + "\n"


def main():
    random.seed(42)
    sections = []

    # Q&A pairs (shuffle for variety)
    qa_items = list(QA_PAIRS)
    random.shuffle(qa_items)
    for q, a in qa_items:
        sections.append(format_qa(q, a))

    # Knowledge paragraphs
    for para in KNOWLEDGE_PARAGRAPHS:
        sections.append(para + "\n")

    # Conversations
    for conv in CONVERSATIONS:
        sections.append(format_conversation(conv))

    # Repeat the data several times with different shuffling for more training signal
    all_text = "\n".join(sections)
    repeated = []
    for i in range(5):
        random.seed(42 + i)
        qa_items = list(QA_PAIRS)
        random.shuffle(qa_items)
        round_sections = []
        for q, a in qa_items:
            round_sections.append(format_qa(q, a))
        for para in KNOWLEDGE_PARAGRAPHS:
            round_sections.append(para + "\n")
        random.shuffle(CONVERSATIONS)
        for conv in CONVERSATIONS:
            round_sections.append(format_conversation(conv))
        repeated.append("\n".join(round_sections))

    final_text = "\n\n".join(repeated)

    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "knowledge_qa.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_text)

    size_kb = len(final_text) / 1024
    n_lines = final_text.count("\n")
    print(f"Dataset created: {output_path}")
    print(f"  Size: {size_kb:.0f} KB ({len(final_text):,} chars)")
    print(f"  Lines: {n_lines:,}")
    print(f"  Q&A pairs: {len(QA_PAIRS)}")
    print(f"  Knowledge paragraphs: {len(KNOWLEDGE_PARAGRAPHS)}")
    print(f"  Conversations: {len(CONVERSATIONS)}")
    print(f"  Repetitions: 5x (with shuffling)")


if __name__ == "__main__":
    main()
