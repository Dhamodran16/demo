# Infranet - Alumni-Student Networking Platform

## Overview

Infranet is a social networking platform designed to bridge the gap between college alumni and current students. The platform facilitates meaningful connections through mentorship matching, Q&A forums, job postings, and networking events. It serves three primary user types: students seeking guidance and opportunities, alumni willing to mentor and share knowledge, and administrators managing the platform.

The platform draws inspiration from successful social networks like LinkedIn, Instagram, and Stack Overflow, combining professional networking features with educational support systems to create a comprehensive alumni-student interaction ecosystem.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
The client-side application is built using React with TypeScript, implementing a modern single-page application (SPA) architecture. The frontend uses Wouter for lightweight routing and TanStack Query for efficient server state management. The UI is constructed with shadcn/ui components built on Radix UI primitives, styled with Tailwind CSS for consistent design and responsive layouts.

The application follows a component-based architecture with clear separation between presentational and container components. Authentication state is managed through React Context, while forms utilize React Hook Form with Zod validation schemas for type-safe data handling.

### Backend Architecture
The server is built on Express.js with TypeScript, following RESTful API principles. The backend implements a layered architecture with clear separation between route handlers, business logic, and data access layers. Authentication is handled through JWT tokens with bcrypt for password hashing.

The storage layer is abstracted through an interface pattern, allowing for flexible database implementations while maintaining consistent data access methods. This design supports future scalability and database migration scenarios.

### Database Design
The application uses Drizzle ORM with PostgreSQL as the primary database. The schema includes core entities for users, profiles, posts, connections, and messages. The database design supports the platform's social networking features with proper relationships between alumni mentors and student mentees.

User profiles are extended with additional information like graduation year, department, current company, and skills to facilitate better matching algorithms. The connection system tracks mentorship relationships with status management for pending, accepted, and rejected connections.

### Authentication & Authorization
The platform implements JWT-based authentication with role-based access control supporting three user types: students, alumni, and faculty/administrators. Email validation enforces institutional domain requirements for students and faculty members to ensure community authenticity.

Session management includes token refresh capabilities and secure logout procedures. The authentication middleware protects API endpoints based on user roles and authentication status.

### Component Library Integration
The UI leverages shadcn/ui for consistent design patterns and accessibility compliance. The component library provides pre-built, customizable components that maintain design consistency across the platform while supporting dark mode and responsive layouts.

### Build & Development Tools
The project uses Vite for fast development builds and hot module replacement. TypeScript provides type safety across the entire stack, while ESBuild handles production optimizations. The build process supports both development and production environments with appropriate optimizations.

## External Dependencies

### Database Services
- **Neon Database**: Serverless PostgreSQL hosting for scalable data storage
- **Drizzle ORM**: Type-safe database operations and schema management

### Authentication & Security
- **bcrypt**: Password hashing for secure user authentication
- **jsonwebtoken**: JWT token generation and verification for session management

### UI & Component Libraries
- **Radix UI**: Accessible, unstyled UI components for consistent user experience
- **Tailwind CSS**: Utility-first CSS framework for responsive design
- **Lucide React**: Icon library for consistent iconography

### Development & Build Tools
- **Vite**: Fast build tool and development server
- **TypeScript**: Static type checking across frontend and backend
- **React Hook Form**: Form handling with validation
- **Zod**: Runtime type validation and schema definition

### State Management & Data Fetching
- **TanStack Query**: Server state management and caching
- **Wouter**: Lightweight routing for single-page application navigation

### Development Environment
- **Replit**: Cloud-based development environment with integrated hosting
- **PostCSS**: CSS processing with Autoprefixer for browser compatibility

The platform is designed to scale with the growing alumni network while maintaining performance and user experience quality. The modular architecture supports feature expansion and integration with external services as the platform evolves.