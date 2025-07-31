import type { Express } from "express";
import { createServer, type Server } from "http";
import { storage } from "./storage";
import { signUpSchema, signInSchema, insertPostSchema, insertConnectionSchema, insertMessageSchema } from "@shared/schema";
import bcrypt from "bcrypt";
import jwt from "jsonwebtoken";

const JWT_SECRET = process.env.JWT_SECRET || "infranet-secret-key";

// Middleware to verify JWT token
const authenticateToken = (req: any, res: any, next: any) => {
  const authHeader = req.headers['authorization'];
  const token = authHeader && authHeader.split(' ')[1];

  if (!token) {
    return res.status(401).json({ message: 'Access token required' });
  }

  jwt.verify(token, JWT_SECRET, (err: any, user: any) => {
    if (err) return res.status(403).json({ message: 'Invalid or expired token' });
    req.user = user;
    next();
  });
};

export async function registerRoutes(app: Express): Promise<Server> {
  
  // Auth routes
  app.post("/api/auth/signup", async (req, res) => {
    try {
      const validatedData = signUpSchema.parse(req.body);
      
      // Check if user already exists
      const existingUser = await storage.getUserByEmail(validatedData.email);
      if (existingUser) {
        return res.status(400).json({ message: "User already exists with this email" });
      }

      // Validate email format based on user type
      if (validatedData.userType === 'student' || validatedData.userType === 'faculty') {
        const emailRegex = /^[a-zA-Z]+\.\d{2}[a-zA-Z]{3}@kongu\.edu$/;
        if (!emailRegex.test(validatedData.email)) {
          return res.status(400).json({ 
            message: "Invalid email format. Use format: name.YYdpt@kongu.edu" 
          });
        }
      }

      // Hash password
      const hashedPassword = await bcrypt.hash(validatedData.password, 10);
      
      // Create user
      const user = await storage.createUser({
        email: validatedData.email,
        password: hashedPassword,
        firstName: validatedData.firstName,
        lastName: validatedData.lastName,
        userType: validatedData.userType,
      });

      // Generate JWT token
      const token = jwt.sign(
        { userId: user.id, email: user.email, userType: user.userType },
        JWT_SECRET,
        { expiresIn: '7d' }
      );

      res.status(201).json({
        message: "User created successfully",
        user: { ...user, password: undefined },
        token
      });
    } catch (error) {
      console.error('Signup error:', error);
      res.status(400).json({ message: "Invalid input data" });
    }
  });

  app.post("/api/auth/signin", async (req, res) => {
    try {
      const validatedData = signInSchema.parse(req.body);
      
      // Find user
      const user = await storage.getUserByEmail(validatedData.email);
      if (!user) {
        return res.status(401).json({ message: "Invalid credentials" });
      }

      // Verify password
      const isValidPassword = await bcrypt.compare(validatedData.password, user.password);
      if (!isValidPassword) {
        return res.status(401).json({ message: "Invalid credentials" });
      }

      // Generate JWT token
      const token = jwt.sign(
        { userId: user.id, email: user.email, userType: user.userType },
        JWT_SECRET,
        { expiresIn: '7d' }
      );

      res.json({
        message: "Sign in successful",
        user: { ...user, password: undefined },
        token
      });
    } catch (error) {
      console.error('Signin error:', error);
      res.status(400).json({ message: "Invalid input data" });
    }
  });

  // Profile routes
  app.get("/api/profile", authenticateToken, async (req: any, res) => {
    try {
      const profile = await storage.getProfile(req.user.userId);
      res.json(profile);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch profile" });
    }
  });

  app.post("/api/profile", authenticateToken, async (req: any, res) => {
    try {
      const profile = await storage.createProfile(req.user.userId, req.body);
      await storage.updateUser(req.user.userId, { profileComplete: true });
      res.status(201).json(profile);
    } catch (error) {
      res.status(400).json({ message: "Failed to create profile" });
    }
  });

  app.put("/api/profile", authenticateToken, async (req: any, res) => {
    try {
      const profile = await storage.updateProfile(req.user.userId, req.body);
      if (!profile) {
        return res.status(404).json({ message: "Profile not found" });
      }
      res.json(profile);
    } catch (error) {
      res.status(400).json({ message: "Failed to update profile" });
    }
  });

  // Post routes
  app.get("/api/posts", authenticateToken, async (req: any, res) => {
    try {
      const limit = parseInt(req.query.limit as string) || 20;
      const offset = parseInt(req.query.offset as string) || 0;
      const posts = await storage.getPosts(limit, offset);
      res.json(posts);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch posts" });
    }
  });

  app.post("/api/posts", authenticateToken, async (req: any, res) => {
    try {
      const validatedData = insertPostSchema.parse(req.body);
      const post = await storage.createPost(req.user.userId, validatedData);
      res.status(201).json(post);
    } catch (error) {
      res.status(400).json({ message: "Failed to create post" });
    }
  });

  app.get("/api/posts/my", authenticateToken, async (req: any, res) => {
    try {
      const posts = await storage.getPostsByAuthor(req.user.userId);
      res.json(posts);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch user posts" });
    }
  });

  // Connection routes
  app.get("/api/connections", authenticateToken, async (req: any, res) => {
    try {
      const connections = await storage.getConnections(req.user.userId);
      res.json(connections);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch connections" });
    }
  });

  app.get("/api/connections/pending", authenticateToken, async (req: any, res) => {
    try {
      const connections = await storage.getPendingConnections(req.user.userId);
      res.json(connections);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch pending connections" });
    }
  });

  app.post("/api/connections", authenticateToken, async (req: any, res) => {
    try {
      const validatedData = insertConnectionSchema.parse(req.body);
      const connection = await storage.createConnection({
        ...validatedData,
        menteeId: req.user.userId
      });
      res.status(201).json(connection);
    } catch (error) {
      res.status(400).json({ message: "Failed to create connection request" });
    }
  });

  app.put("/api/connections/:id/status", authenticateToken, async (req: any, res) => {
    try {
      const { status } = req.body;
      const connection = await storage.updateConnectionStatus(req.params.id, status);
      if (!connection) {
        return res.status(404).json({ message: "Connection not found" });
      }
      res.json(connection);
    } catch (error) {
      res.status(400).json({ message: "Failed to update connection status" });
    }
  });

  // Message routes
  app.get("/api/messages/:userId", authenticateToken, async (req: any, res) => {
    try {
      const messages = await storage.getMessages(req.user.userId, req.params.userId);
      res.json(messages);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch messages" });
    }
  });

  app.post("/api/messages", authenticateToken, async (req: any, res) => {
    try {
      const validatedData = insertMessageSchema.parse(req.body);
      const message = await storage.createMessage(req.user.userId, validatedData);
      res.status(201).json(message);
    } catch (error) {
      res.status(400).json({ message: "Failed to send message" });
    }
  });

  // Search routes
  app.get("/api/search/users", authenticateToken, async (req: any, res) => {
    try {
      const query = req.query.q as string || '';
      const filters = {
        userType: req.query.userType as string,
      };
      const users = await storage.searchUsers(query, filters);
      res.json(users.map(user => ({ ...user, password: undefined })));
    } catch (error) {
      res.status(500).json({ message: "Failed to search users" });
    }
  });

  // Analytics routes (admin only)
  app.get("/api/analytics/users", authenticateToken, async (req: any, res) => {
    try {
      if (req.user.userType !== 'faculty') {
        return res.status(403).json({ message: "Access denied" });
      }
      const stats = await storage.getUserStats();
      res.json(stats);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch user analytics" });
    }
  });

  app.get("/api/analytics/connections", authenticateToken, async (req: any, res) => {
    try {
      if (req.user.userType !== 'faculty') {
        return res.status(403).json({ message: "Access denied" });
      }
      const stats = await storage.getConnectionStats();
      res.json(stats);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch connection analytics" });
    }
  });

  app.get("/api/analytics/posts", authenticateToken, async (req: any, res) => {
    try {
      if (req.user.userType !== 'faculty') {
        return res.status(403).json({ message: "Access denied" });
      }
      const stats = await storage.getPostStats();
      res.json(stats);
    } catch (error) {
      res.status(500).json({ message: "Failed to fetch post analytics" });
    }
  });

  const httpServer = createServer(app);
  return httpServer;
}
