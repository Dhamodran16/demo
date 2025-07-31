import { 
  type User, 
  type Profile, 
  type Post, 
  type Connection, 
  type Message,
  type InsertUser, 
  type InsertProfile, 
  type InsertPost, 
  type InsertConnection,
  type InsertMessage 
} from "@shared/schema";
import { randomUUID } from "crypto";

export interface IStorage {
  // User operations
  getUser(id: string): Promise<User | undefined>;
  getUserByEmail(email: string): Promise<User | undefined>;
  createUser(user: InsertUser): Promise<User>;
  updateUser(id: string, updates: Partial<User>): Promise<User | undefined>;
  
  // Profile operations
  getProfile(userId: string): Promise<Profile | undefined>;
  createProfile(userId: string, profile: InsertProfile): Promise<Profile>;
  updateProfile(userId: string, updates: Partial<Profile>): Promise<Profile | undefined>;
  
  // Post operations
  getPosts(limit: number, offset: number): Promise<Post[]>;
  getPostsByAuthor(authorId: string): Promise<Post[]>;
  createPost(authorId: string, post: InsertPost): Promise<Post>;
  updatePost(id: string, updates: Partial<Post>): Promise<Post | undefined>;
  deletePost(id: string): Promise<boolean>;
  
  // Connection operations
  getConnections(userId: string): Promise<Connection[]>;
  getPendingConnections(userId: string): Promise<Connection[]>;
  createConnection(connection: InsertConnection): Promise<Connection>;
  updateConnectionStatus(id: string, status: string): Promise<Connection | undefined>;
  
  // Message operations
  getMessages(userId1: string, userId2: string): Promise<Message[]>;
  createMessage(senderId: string, message: InsertMessage): Promise<Message>;
  markMessageAsRead(id: string): Promise<boolean>;
  
  // Search operations
  searchUsers(query: string, filters?: any): Promise<User[]>;
  
  // Analytics (for admin dashboard)
  getUserStats(): Promise<{ totalUsers: number; students: number; alumni: number; faculty: number }>;
  getConnectionStats(): Promise<{ totalConnections: number; activeConnections: number }>;
  getPostStats(): Promise<{ totalPosts: number; questions: number; jobs: number; events: number }>;
}

export class MemStorage implements IStorage {
  private users: Map<string, User>;
  private profiles: Map<string, Profile>;
  private posts: Map<string, Post>;
  private connections: Map<string, Connection>;
  private messages: Map<string, Message>;

  constructor() {
    this.users = new Map();
    this.profiles = new Map();
    this.posts = new Map();
    this.connections = new Map();
    this.messages = new Map();
  }

  // User operations
  async getUser(id: string): Promise<User | undefined> {
    return this.users.get(id);
  }

  async getUserByEmail(email: string): Promise<User | undefined> {
    return Array.from(this.users.values()).find(user => user.email === email);
  }

  async createUser(insertUser: InsertUser): Promise<User> {
    const id = randomUUID();
    const user: User = {
      ...insertUser,
      id,
      profileComplete: false,
      createdAt: new Date(),
      updatedAt: new Date(),
    };
    this.users.set(id, user);
    return user;
  }

  async updateUser(id: string, updates: Partial<User>): Promise<User | undefined> {
    const user = this.users.get(id);
    if (!user) return undefined;
    
    const updatedUser = { ...user, ...updates, updatedAt: new Date() };
    this.users.set(id, updatedUser);
    return updatedUser;
  }

  // Profile operations
  async getProfile(userId: string): Promise<Profile | undefined> {
    return Array.from(this.profiles.values()).find(profile => profile.userId === userId);
  }

  async createProfile(userId: string, insertProfile: InsertProfile): Promise<Profile> {
    const id = randomUUID();
    const profile: Profile = { 
      ...insertProfile, 
      id, 
      userId,
      department: insertProfile.department || null,
      graduationYear: insertProfile.graduationYear || null,
      degree: insertProfile.degree || null,
      currentCompany: insertProfile.currentCompany || null,
      position: insertProfile.position || null,
      bio: insertProfile.bio || null,
      skills: insertProfile.skills || null,
      linkedin: insertProfile.linkedin || null,
      avatar: insertProfile.avatar || null,
      isPlaced: insertProfile.isPlaced || null,
    };
    this.profiles.set(id, profile);
    return profile;
  }

  async updateProfile(userId: string, updates: Partial<Profile>): Promise<Profile | undefined> {
    const profile = Array.from(this.profiles.values()).find(p => p.userId === userId);
    if (!profile) return undefined;
    
    const updatedProfile = { ...profile, ...updates };
    this.profiles.set(profile.id, updatedProfile);
    return updatedProfile;
  }

  // Post operations
  async getPosts(limit: number, offset: number): Promise<Post[]> {
    const allPosts = Array.from(this.posts.values())
      .sort((a, b) => (b.createdAt?.getTime() || 0) - (a.createdAt?.getTime() || 0));
    return allPosts.slice(offset, offset + limit);
  }

  async getPostsByAuthor(authorId: string): Promise<Post[]> {
    return Array.from(this.posts.values())
      .filter(post => post.authorId === authorId)
      .sort((a, b) => (b.createdAt?.getTime() || 0) - (a.createdAt?.getTime() || 0));
  }

  async createPost(authorId: string, insertPost: InsertPost): Promise<Post> {
    const id = randomUUID();
    const post: Post = {
      ...insertPost,
      id,
      authorId,
      likes: 0,
      createdAt: new Date(),
      tags: insertPost.tags || null,
    };
    this.posts.set(id, post);
    return post;
  }

  async updatePost(id: string, updates: Partial<Post>): Promise<Post | undefined> {
    const post = this.posts.get(id);
    if (!post) return undefined;
    
    const updatedPost = { ...post, ...updates };
    this.posts.set(id, updatedPost);
    return updatedPost;
  }

  async deletePost(id: string): Promise<boolean> {
    return this.posts.delete(id);
  }

  // Connection operations
  async getConnections(userId: string): Promise<Connection[]> {
    return Array.from(this.connections.values())
      .filter(conn => (conn.mentorId === userId || conn.menteeId === userId) && conn.status === 'accepted');
  }

  async getPendingConnections(userId: string): Promise<Connection[]> {
    return Array.from(this.connections.values())
      .filter(conn => conn.mentorId === userId && conn.status === 'pending');
  }

  async createConnection(insertConnection: InsertConnection): Promise<Connection> {
    const id = randomUUID();
    const connection: Connection = {
      ...insertConnection,
      id,
      status: 'pending',
      createdAt: new Date(),
    };
    this.connections.set(id, connection);
    return connection;
  }

  async updateConnectionStatus(id: string, status: string): Promise<Connection | undefined> {
    const connection = this.connections.get(id);
    if (!connection) return undefined;
    
    const updatedConnection = { ...connection, status };
    this.connections.set(id, updatedConnection);
    return updatedConnection;
  }

  // Message operations
  async getMessages(userId1: string, userId2: string): Promise<Message[]> {
    return Array.from(this.messages.values())
      .filter(msg => 
        (msg.senderId === userId1 && msg.receiverId === userId2) ||
        (msg.senderId === userId2 && msg.receiverId === userId1)
      )
      .sort((a, b) => (a.createdAt?.getTime() || 0) - (b.createdAt?.getTime() || 0));
  }

  async createMessage(senderId: string, insertMessage: InsertMessage): Promise<Message> {
    const id = randomUUID();
    const message: Message = {
      ...insertMessage,
      id,
      senderId,
      read: false,
      createdAt: new Date(),
    };
    this.messages.set(id, message);
    return message;
  }

  async markMessageAsRead(id: string): Promise<boolean> {
    const message = this.messages.get(id);
    if (!message) return false;
    
    const updatedMessage = { ...message, read: true };
    this.messages.set(id, updatedMessage);
    return true;
  }

  // Search operations
  async searchUsers(query: string, filters?: any): Promise<User[]> {
    const searchTerm = query.toLowerCase();
    return Array.from(this.users.values()).filter(user => {
      const matchesQuery = user.firstName.toLowerCase().includes(searchTerm) ||
                          user.lastName.toLowerCase().includes(searchTerm) ||
                          user.email.toLowerCase().includes(searchTerm);
      
      if (!matchesQuery) return false;
      
      if (filters?.userType && user.userType !== filters.userType) return false;
      
      return true;
    });
  }

  // Analytics operations
  async getUserStats(): Promise<{ totalUsers: number; students: number; alumni: number; faculty: number }> {
    const users = Array.from(this.users.values());
    return {
      totalUsers: users.length,
      students: users.filter(u => u.userType === 'student').length,
      alumni: users.filter(u => u.userType === 'alumni').length,
      faculty: users.filter(u => u.userType === 'faculty').length,
    };
  }

  async getConnectionStats(): Promise<{ totalConnections: number; activeConnections: number }> {
    const connections = Array.from(this.connections.values());
    return {
      totalConnections: connections.length,
      activeConnections: connections.filter(c => c.status === 'accepted').length,
    };
  }

  async getPostStats(): Promise<{ totalPosts: number; questions: number; jobs: number; events: number }> {
    const posts = Array.from(this.posts.values());
    return {
      totalPosts: posts.length,
      questions: posts.filter(p => p.type === 'question').length,
      jobs: posts.filter(p => p.type === 'job').length,
      events: posts.filter(p => p.type === 'event').length,
    };
  }
}

export const storage = new MemStorage();
